"""Capture a read-only, archive-pinned protection snapshot before or after maintenance."""
import argparse
import base64
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import zlib

REPO = Path(__file__).resolve().parents[2]
REMOTE = Path(__file__).with_name("protect_remote.py")
PRIOR = "5dd165dacf528f977e93f099b6534c97363b3c5ff653ee73b359b2da65cfcf79"
OMIT = {"original_raw_root_metadata_only", "immutable_train_release_root", "frozen_val_root"}
RECOVERY = {"304d6662352cb42e8d5d334b0ff34dd15eefd06de5cf8f778a5766858fde54f2",
            "1eb69a975de2adbeab8cc91ac65b787d85a3ec9c489b4e6c112eb95d86f57592"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, content):
    with path.open("xb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()


def inputs(out):
    exp = out.parent.parent
    prior = exp / "pcss-phase4-storage-governance-20261210/authorized-cleanup/PROTECTED_AFTER.json"
    require(sha(prior) == PRIOR, "Prior protected inventory not authenticated")
    old = json.loads(prior.read_bytes())
    roots = {p: x["category"] for p, x in old["protected_roots_stats"].items() if x["category"] not in OMIT}
    files, endpoints = {}, set()

    def add(path, category, digest=None, size=None, resolved=None):
        old_sha = files.get(path, {}).get("sha256")
        require(not old_sha or old_sha == digest, "Conflicting evidence " + path)
        files[path] = dict(category=category, sha256=digest, bytes=size, resolved_path=resolved or path)

    for p, x in old["files"].items():
        if "/dataset/" in p or "/frozen_val/" in p:
            continue
        add(p, x["categories"], x["sha256"], x["bytes"], x["resolved_path"])
        if any(k in x["categories"] for k in ("phase2_protected_checkpoint", "phase34_protected_checkpoint",
                                              "excluded_temp_e050")):
            endpoints.add(p)
    require(len(endpoints) == 37, "Prior endpoint set changed")
    p1 = json.loads((REPO / "configs/pcss_phase1/phase1.json").read_bytes())
    for ck in p1["checkpoints"]:
        if ck["status"] == "available":
            add(ck["path"], ["phase1_bound"], ck["sha256"])
            endpoints.add(ck["path"])
    require(len(endpoints) == 45, "Phase 1 roster changed")
    best = {x["checkpoint_sha256"] for n in range(2, 6)
            for table in (REPO / "results" / f"pcss_phase{n}").rglob("*best_and_last.csv")
            for x in read_csv(table)}
    require(len(best) == 29, "Best/Last roster changed")
    runs, protected = {}, {}
    for row in read_csv(exp.parent / "files.csv"):
        if not row["archive"].startswith("exp18/pcss-phase5-yolo26-seed42-20261210/"):
            continue
        p = row["server_path"]
        label = "p5_evidence"
        if "/formal/" in p and "/checkpoints/" in p and p.endswith(".pt"):
            root, rel = p.split("/formal/")
            arm = rel.split("/")[0]
            runs.setdefault(root, set()).add(arm)
            if not (row["sha256"] in best | RECOVERY or p.endswith("/E000.pt")):
                continue
            endpoints.add(p)
            protected[p] = row["sha256"]
            label = "p5_protected_checkpoint"
        elif p.endswith(".pt") and p.endswith("yolo26n-seg.pt"):
            label = "p5_coco"
        elif p.endswith((".cache", ".pt")):
            continue
        elif p.endswith(".packet"):
            label = "p5_failure_packet"
        elif p.endswith(("steps.jsonl", "epochs.jsonl")):
            label = "p5_ledger"
        elif "/val/" in p or "/val_e2e/" in p:
            label = "p5_val"
        elif p.endswith(".onnx"):
            label = "p5_onnx"
        require(row["kind"] == "file" and row["server_status"] == "RESIDENT", p)
        add(p, [label], row["sha256"], int(row["bytes"]))
    require(len(runs) == 4 and len(protected) == 14 and RECOVERY <= set(protected.values()), "Phase 5 changed")
    require(best <= {files[k]["sha256"] for k in endpoints}, "Missing protected Best/Last")
    for root, arms in runs.items():
        controls = ["CONFIG.json", "TRAINING_PROFILE.json", "REPLAY_PASS.json", "FIXTURES.json",
                    "SMOKE_PASS.json", "SMOKE_EXIT.json", "FORMAL_EXIT.json", "SUPERVISOR.log",
                    "LAUNCH_END.txt", "LAUNCH_EXIT.txt", *[f"FORMAL_EXIT_{k}.json" for k in sorted(arms)]]
        for f in controls:
            p = root + "/" + f
            if p not in files:
                add(p, ["p5_control"])
    current = next(p for p in runs if len(runs[p]) == 3)
    for f in ("tools/exp18/checkpoint.py", "tools/exp18/data.py", "configs/exp18/formal_h200/protocol.json",
              "tools/pcss_phase5/model.py", "tools/pcss_phase5/packets.py", "tools/pcss_phase5/run.py",
              "tools/pcss_phase5/runtime.py", "tools/pcss_phase5/eval.py", "tools/pcss_phase5/export.py",
              "tools/pcss_phase5/paper_val.py"):
        add(current + "/source/" + f, ["p5_deployed_code"],
            sha(REPO / f) if f in ("tools/exp18/checkpoint.py", "tools/exp18/data.py") else None)
    replay = list(read_csv(REPO / "results/pcss_phase6/evaluation/replay_plan.csv"))
    require(len(replay) == 3, "Phase 6 replay plan changed")
    for row in replay:
        base = current + "/formal/" + row["arm"]
        name = base + "/checkpoints/E" + row["epoch"]
        require(protected[name + ".pt"] == row["checkpoint_sha256"], name)
        require(name + ".receipt.json" in files, name)
        receipt = base + "/val/validation_" + row["epoch"] + "_MASTER_STANDARD.json"
        require(files[receipt]["sha256"] == row["receipt_sha256"], receipt)
    return dict(files=files, roots=roots, endpoints=sorted(endpoints), replay=replay, current=current,
                best_last_count=len(best), phase1_historical_missing=1,
                prior_snapshot_sha256=PRIOR, source_sha256=sha(REMOTE))


def endpoint_bytes(roster, live):
    fields = ("server_path", "sha256", "bytes", "device", "inode", "nlink")
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({"server_path": p, **{k: live[p][k] for k in fields[1:]}} for p in roster)
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["before", "after"])
    parser.add_argument("out", type=Path, help="private governance/protection directory")
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--host", default="borescope7")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    before = args.mode == "before"
    binding = out / "PROTECTED_SNAPSHOT_BINDINGS.json"
    roster = out / "PROTECTED_ENDPOINTS_LIVE.csv"
    dest = out / f"PROTECTED_{args.mode.upper()}.json"
    require(not dest.exists(), "Existing evidence preserved")
    if before:
        data = inputs(out)
    else:
        previous = json.loads((out / "PROTECTED_BEFORE.json").read_bytes())
        require(previous["snapshot_bindings_sha256"] == sha(binding), "Bindings changed")
        data = json.loads(binding.read_bytes())
    require(sha(REMOTE) == data["source_sha256"], "Protection program changed")
    header = b"PAYLOAD = " + repr(base64.b64encode(zlib.compress(encode(data)))).encode() + b"\n"
    venv = next(p for p, k in data["roots"].items() if k == "active_venv_root_key_files")
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "HostKeyAlias=" + args.host_key_alias, "-o", "ServerAliveInterval=10",
               args.host, "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 " + venv + "/bin/python -B -"]
    proc = subprocess.run(command, input=header + REMOTE.read_bytes(), capture_output=True, timeout=420)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[-1500:])
    snapshot = json.loads(zlib.decompress(base64.b64decode(proc.stdout)))
    require(snapshot["status"] == "PASS" and snapshot["files"].keys() == data["files"].keys(), "Invalid snapshot")
    endpoints = endpoint_bytes(data["endpoints"], snapshot["files"])
    if before:
        write(binding, encode(data))
        write(roster, endpoints)
    snapshot.update(stage=args.mode, snapshot_bindings_sha256=sha(binding),
                    protected_endpoints_csv_sha256=hashlib.sha256(endpoints).hexdigest())
    write(dest, encode(snapshot))
    if not before:
        changed = sorted(p for p in data["files"] if snapshot["files"][p] != previous["files"][p])
        match = not changed and snapshot["snapshot_sha256"] == previous["snapshot_sha256"] and endpoints == roster.read_bytes()
        diff = dict(status="PASS" if match else "HOLD", before_sha256=sha(out / "PROTECTED_BEFORE.json"),
                    after_sha256=sha(dest), changed=changed, snapshot_sha256=snapshot["snapshot_sha256"],
                    protected_file_count=len(data["files"]), protected_root_count=len(data["roots"]),
                    protected_endpoint_count=len(data["endpoints"]), cpu_load=snapshot["cpu_load"])
        write(out / "PROTECTED_INDEPENDENT_DIFF.json", encode(diff))
        require(match, "Protection difference")
    print(args.mode, snapshot["status"], len(data["files"]), len(data["roots"]), len(data["endpoints"]),
          sha(roster), snapshot["snapshot_sha256"])


if __name__ == "__main__":
    main()
