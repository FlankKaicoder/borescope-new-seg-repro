"""Stage only the missing, closed launcher and forensic controls of Phase 5.

Use after supplement_pch.py. No remote mutation and no archive index publication.
"""
import argparse
import csv
import json
from pathlib import Path
from supplement_pch import (BASE, ROOTS, REMOTE_ASSERTIONS, run_remote, save_json, save_bytes,
                            sha_file, stream, verify_integrity, stage_rows)

RUNS = ("run-01", "run-02", "run-03", "run-04-pcss12")
REMOTE = REMOTE_ASSERTIONS + r"""
roots = json.loads(sys.argv[1])
records, terminals = [], {}


def add(path):
    s = stamp(regular(path))
    row = dict(s, server_path=str(path), member=str(path).lstrip('/'), sha256=digest(path))
    check(stamp(regular(path)) == s, 'file changed during qualification')
    records.append(row)


for i, base in enumerate(roots):
    root = Path(base)
    names = ['DEPLOYMENT.json','CONFIG.json','LAUNCH_EXIT.txt','LAUNCH_START.txt','LAUNCH_END.txt',
             'LAUNCH_INPUT_CHECK.txt','SUPERVISOR.log','SUPERVISOR.pid','SMOKE_PASS.json','SMOKE_EXIT.json',
             'REPLAY_PASS.json','TRAINING_PROFILE.json','FIXTURES.json','FORMAL_EXIT.json','PRELAUNCH_DISK.txt']
    names += ['OPTIONAL_GATE.json'] if i == 3 else ['RESUME_PROBE.log', 'resume_probe/RESUME_PROOF.json']
    if i == 2:
        names += ['admission_recovery/EXIT_CODE','admission_recovery/CONTINUE.json','admission_recovery/SUPERVISOR.pid']
    codes = json.loads((root / 'FORMAL_EXIT.json').read_bytes())
    expected = [{'j0':1},{'j0':1},{'j0':0,'j1':0,'pcss':0},{'pcss':0}][i]
    check(codes==expected and json.loads((root / 'DEPLOYMENT.json').read_bytes())['base']==base,'unrecognized deployment')
    raw_exit = int((root / 'LAUNCH_EXIT.txt').read_text())
    check(raw_exit == (0 if i==3 else 1), 'launch exit mismatch')
    final_exit = raw_exit
    if i==2:
        final_exit = int((root / 'admission_recovery/EXIT_CODE').read_text())
        continued = json.loads((root / 'admission_recovery/CONTINUE.json').read_bytes())
        check(final_exit==0 and continued['completed_smoke_sha256']==json.loads((root / 'SMOKE_PASS.json').read_bytes())['arm_done_sha256'],
              'admission recovery mismatch')
    ends = {}
    for arm, code in codes.items():
        control = f'FORMAL_EXIT_{arm}.json'
        body = json.loads((root / control).read_bytes())
        leaf = 'HOLD.json' if code else 'DONE.json'
        terminal = root / 'formal' / arm / leaf
        regular(terminal)
        check(body['arm']==arm and body['returncode']==code and body['terminal_file']==leaf
              and body['terminal_sha256']==digest(terminal), 'terminal digest mismatch')
        names.append(control)
        ends[arm] = body
    terminals[base] = dict(raw_exit=raw_exit,launch_exit=final_exit,terminal=ends)
    for name in names:
        add(root / name)
add(Path(roots[0]+'_fu2756')/'FORENSIC_HOLD.json')
for suffix in ('', '_r2', '_r3', '_r3_admitted', '_lambda12'):
    report = Path('/root/p5report_y26_seed42_20261210'+suffix)
    check(int((report/'EXIT_CODE').read_bytes()) == 0, 'Unexpected report exit')
    for leaf in ('DEPLOYMENT.json','END_TIME','EXIT_CODE','START_TIME','stderr.log','stdout.log','SUPERVISOR.pid','SUPERVISOR.log'):
        add(report/leaf)
for suffix, code, names in [
        ('_u2756',1,['forensic.py','PROBE.pid']), ('_u2756_r2',0,['forensic.py','PROBE.pid']),
        ('_u2756_fix',127,['job.sh','PID','VERIFIED_PID','VERIFIED_EXIT_CODE']),
        ('_u1986',0,['PID','job.sh','forensic_cv2.py'])]:
    probe = Path('/root/p5forensic_src_seed42_20261210'+suffix)
    check(int((probe/'EXIT_CODE').read_bytes())==code, 'Unexpected probe exit')
    for leaf in names+['PROBE.log','EXIT_CODE']:
        add(probe/leaf)
print(json.dumps({'members':records,'terminal':terminals}))
"""


def collect(ssh):
    return json.loads(run_remote(ssh, "", REMOTE, json.dumps(ROOTS, separators=(",",":"))))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def merge(root, supplement, folders):
    for name in ("files.csv", "index.csv"):
        rows = [row for folder in folders for row in read_csv(folder / name)]
        key = "server_path" if name == "files.csv" else "package"
        keys = {r[key] for r in rows}
        with (root / name).open(encoding="utf-8-sig", newline="") as source:
            previous = csv.DictReader(source)
            if (list(rows[0]) != previous.fieldnames or len(keys) != len(rows)
                    or any(r[key] in keys for r in previous)):
                raise ValueError("Schema or duplicate conflict")
        with (supplement / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(args):
    root, parent = args.root.resolve(strict=True), args.supplement.resolve(strict=True)
    parent.relative_to(root)
    output = parent / args.attempt
    output.resolve().relative_to(parent)
    output.mkdir(exist_ok=False)
    phase = root / "exp18/pcss-phase5-yolo26-seed42-20261210"
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    before = collect(ssh)
    save_json(output / "BEFORE.json", before)
    prior = {}
    with (root / "files.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["server_path"].startswith((BASE, "/root/p5report_y26_seed42_20261210", "/root/p5forensic_src_seed42_20261210")):
                prior[r["server_path"]] = (r["archive"], r["sha256"], int(r["bytes"]))
    controls = {}
    for i, (base, name) in enumerate(zip(ROOTS, RUNS, strict=True)):
        run = phase / name
        watch = run / ("watch-attempt-02" if i==2 else "watch") / "WATCH_CONCLUSION.json"
        terminal = json.loads(watch.read_bytes())
        if i<2:
            if {k for k,v in terminal["terminal"].items() if v is None} != {"j1","pcss"}:
                raise ValueError("Unexpected unstarted arms")
            terminal["terminal"] = {k:v for k,v in terminal["terminal"].items() if v is not None}
        if terminal["server_base"] != base or any(terminal[k]!=before["terminal"][base][k] for k in ("launch_exit","terminal")):
            raise ValueError("Watcher disagrees with server")
        for arm in terminal["terminal"]:
            folder = run / ("formal-"+arm)
            for leaf, value in json.loads((folder/"VERIFIED.json").read_bytes())["run_control_sha256"].items():
                if not leaf.isascii() or Path(leaf).name != leaf or "test" in leaf.lower():
                    raise ValueError("Invalid control name")
                path = folder / "run-controls" / leaf
                if value != sha_file(path):
                    raise ValueError("Original archived control changed")
                controls[base+"/"+leaf] = path
        controls[base+"/PRELAUNCH_DISK.txt"] = run / "execution/PRELAUNCH_DISK.txt"
        if i!=3:
            controls[base+"/resume_probe/RESUME_PROOF.json"] = run / "preflight/RESUME_PROOF.json"
    for key, path in controls.items():
        prior[key] = (str(path.relative_to(root)), sha_file(path), path.stat().st_size)
    members, preserved = [], []
    for row in before["members"]:
        match = prior.get(row["server_path"])
        if not match:
            members.append(row)
            continue
        if (row["sha256"],row["bytes"]) != match[1:]:
            raise ValueError("Previous control and remote differ: "+row["server_path"])
        preserved.append(dict(row, previous=match[0]))
    save_json(output / "PRESERVED.json", preserved)
    archive = output / "launcher-controls.tar.gz"
    stream(ssh, output, archive, members)
    verify_integrity(archive, members)
    after = collect(ssh)
    save_json(output / "AFTER.json", after)
    if before != after:
        raise ValueError("Source changed during transfer")
    save_json(output / "REMOTE_INVENTORY.json", {"members": members})
    save_bytes(output / "REMOTE_SHA256SUMS", "".join(f"{r['sha256']}  {r['member']}\n" for r in members).encode())
    receipt = {"status":"VERIFIED", "archive":archive.name, "sha256":sha_file(archive),
               "member_count":len(members), "archive_bytes":archive.stat().st_size,
               "uncompressed_bytes":sum(r["bytes"] for r in members), "prior_match_count":len(preserved),
               "server_roots":sorted({"/".join(r["server_path"].split("/")[:3]) for r in members}), "server_files_removed":0, "server_archive_created":False}
    save_json(output / "VERIFIED.json", receipt)
    stage_rows(root, output, receipt, members, kind="launcher-control-supplement")
    save_bytes(output / "SHA256SUMS", "".join(f"{sha_file(p)}  {p.name}\n" for p in sorted(output.iterdir())).encode())
    pch = parent / args.pch
    from time import monotonic, sleep
    deadline = monotonic()+300
    while not (pch/"SHA256SUMS").is_file():
        if (pch/"HOLD.json").is_file() or monotonic()>deadline:
            raise ValueError("PCH verification incomplete")
        sleep(2)
    expected = json.loads((pch/"VERIFIED.json").read_bytes())
    if expected["status"]!="VERIFIED" or expected["sha256"] != sha_file(pch/expected["archive"]):
        raise ValueError("PCH receipt differs")
    merge(root, parent, [pch, output])
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--supplement",type=Path,required=True)
    parser.add_argument("--host-key-alias",required=True)
    parser.add_argument("--pch",default="pch02")
    parser.add_argument("--attempt",default="launcher")
    run(parser.parse_args())
