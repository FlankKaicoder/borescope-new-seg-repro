"""Watch one approved Phase 5 supervisor and verify each arm archive at closure."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from tools.pcss_phase3.archive_arm import write_json, sha_file
from tools.pcss_phase3.archive_index import publish

from .archive_arm import OPTIONAL_SCOPE, check_scope

REMOTE = """
from pathlib import Path
import json, sys
base=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_text()) if p.is_file() else None
def last(path):
    if not path.is_file():
        return None
    with path.open('rb') as f:
        length=f.seek(0,2)
        f.seek(max(0,length-32768))
        contents=f.read().splitlines()
    for line in reversed(contents):
        try:
            row=json.loads(line)
            return {'epoch':row['epoch'],'step':row['step']}
        except (ValueError,KeyError,UnicodeDecodeError):
            continue
    return None
recovery = sys.argv[2] == 'recovery'
arms = ('pcss',) if len(sys.argv) == 4 and sys.argv[3] == 'pcss12' else ('j0','j1','pcss')
control_root = base/'admission_recovery' if recovery else base
pidfile=control_root/'SUPERVISOR.pid'
exitfile=control_root/('EXIT_CODE' if recovery else 'LAUNCH_EXIT.txt')
print(json.dumps({'alive': (Path('/proc')/pidfile.read_text().strip()).is_dir() if pidfile.is_file() else None,
                  'exit': exitfile.read_text().strip() if exitfile.is_file() else None,
                  'smoke':read(base/'SMOKE_EXIT.json'),'smoke_pass':(base/'SMOKE_PASS.json').is_file(),
                  'arms':{arm:{'terminal':read(base/f'FORMAL_EXIT_{arm}.json'),
                               'hold':read(base/'formal'/arm/'HOLD.json'),
                               'smoke_terminal': any((base/'smoke'/arm/k).is_file() for k in ('DONE.json','HOLD.json')),
                               'last_epoch':last(base/'formal'/arm/'epochs.jsonl'),
                               'last_step':last(base/'formal'/arm/'steps.jsonl')}
                          for arm in arms}}))
"""


def arm_path(root, stage, arm, attempt):
    return root / (f"{stage}-{arm}" + ("" if attempt == 1 else f"-attempt-{attempt:02d}"))


def archive_one(args, logs, stage, arm):
    for attempt in range(1, 9):
        folder = arm_path(args.output, stage, arm, attempt)
        seal = folder / "VERIFIED.json"
        if seal.is_file():
            data = json.loads(seal.read_bytes())
            scope = OPTIONAL_SCOPE if args.optional_pcss12 else None
            if (data["server_base"], data["arm"], data["stage"], data.get("run_scope")) != (args.base, arm, stage, scope):
                raise ValueError("Existing archive does not bind this run")
            if not (folder / "INDEX_UPDATE.json").is_file():
                subprocess.run([sys.executable, "-B", "-m", "tools.pcss_phase3.archive_index",
                                "--index-root", str(args.index_root), "--verified-arm", str(folder)], check=True)
            return folder
        if folder.exists():
            continue
        argv = [sys.executable, "-B", "-m", "tools.pcss_phase5.archive_arm",
                "--host-key-alias", args.host_key_alias, "--base", args.base,
                "--arm", arm, "--stage", stage, "--output", str(args.output),
                "--index-root", str(args.index_root), "--attempt", str(attempt)]
        if args.optional_pcss12:
            argv.append("--optional-pcss12")
        with (logs / f"{stage}-{arm}-attempt-{attempt:02d}.log").open("xb") as stream:
            result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode == 0 and seal.is_file():
            return folder
        if seal.is_file():
            # Recover index publication from the already verified local bytes.
            data = json.loads(seal.read_bytes())
            inventory_file = folder / "REMOTE_INVENTORY.json"
            if (data["sha256"] != sha_file(folder/data["archive"])
                    or data["remote_inventory_sha256"] != sha_file(inventory_file)):
                raise ValueError("Archive changed while retrying index publication")
            publish(args.index_root, folder, data, json.loads(inventory_file.read_bytes())["members"])
            return folder
        time.sleep(30)
    raise RuntimeError(f"Verified {stage} {arm} archive not yet available")


def watch(args):
    arms = check_scope(args.base, args.output, args.optional_pcss12)
    if args.optional_pcss12 and args.admission_recovery:
        raise ValueError("The optional PCSS ×12 run has its own launcher")
    name = "watch" if args.attempt == 1 else f"watch-attempt-{args.attempt:02d}"
    logs = args.output / name
    logs.mkdir(exist_ok=False)
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
           "-o", f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    mode = "recovery" if args.admission_recovery else "launch"
    command = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - " + shlex.quote(args.base) + " " + mode
    if args.optional_pcss12:
        command += " " + OPTIONAL_SCOPE
    archived = {"smoke": {}, "formal": {}}
    last_signature = None
    with (logs / "watch.jsonl").open("x", encoding="utf-8", newline="\n") as journal:
        def append(payload):
            journal.write(json.dumps({"observed_at": datetime.now(timezone.utc).isoformat(), **payload},
                                     ensure_ascii=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        while True:
            try:
                output = subprocess.check_output(ssh+[command], input=REMOTE.encode(), timeout=45)
                state = json.loads(output)
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                append({"connection_retry": str(error)})
                time.sleep(args.interval)
                continue
            append(state)
            signature = tuple(((row["last_epoch"] or {}).get("epoch", 0)//5, bool(row["terminal"]), bool(row["hold"]))
                              for row in state["arms"].values())
            if signature != last_signature:
                print(json.dumps({name: {"last_epoch": row["last_epoch"], "terminal": row["terminal"]}
                                  for name, row in state["arms"].items()}), flush=True)
                last_signature = signature
            if state["smoke"] is not None:
                for arm in arms:
                    if state["arms"][arm]["smoke_terminal"] and arm not in archived["smoke"]:
                        folder = archive_one(args, logs, "smoke", arm)
                        archived["smoke"][arm] = folder.name
                        print(f"Verified Smoke archive {folder.name}", flush=True)
            for arm in arms:
                if state["arms"][arm]["terminal"] and arm not in archived["formal"]:
                    folder = archive_one(args, logs, "formal", arm)
                    archived["formal"][arm] = folder.name
                    print(f"Verified formal archive {folder.name}", flush=True)
            if state["exit"] is not None:
                conclusion = {"server_base": args.base, "launch_exit": int(state["exit"]),
                    "supervisor": mode, "archives": archived,
                    "terminal": {k:v["terminal"] for k,v in state["arms"].items()}}
                if args.optional_pcss12:
                    conclusion["run_scope"] = OPTIONAL_SCOPE
                    if conclusion["launch_exit"] == 0 and (
                            state["smoke"] != {"pcss": 0} or not state["smoke_pass"]
                            or (state["arms"]["pcss"]["terminal"] or {}).get("status") != "TRAIN_COMPLETE"
                            or any(set(stage) != set(arms) for stage in archived.values())):
                        raise RuntimeError("Successful optional launcher lacks its verified Smoke or formal archive")
                write_json(logs / "WATCH_CONCLUSION.json", conclusion)
                return
            if state["alive"] is False:
                raise RuntimeError("Phase 5 supervisor disappeared without a terminal receipt")
            time.sleep(args.interval)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True)
    cli.add_argument("--host-key-alias", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--index-root", type=Path, required=True)
    cli.add_argument("--interval", type=int, default=60)
    cli.add_argument("--attempt", type=int, default=1)
    cli.add_argument("--admission-recovery", action="store_true")
    cli.add_argument("--optional-pcss12", action="store_true", help="Watch the independent PCSS weight-12 single arm")
    watch(cli.parse_args())
