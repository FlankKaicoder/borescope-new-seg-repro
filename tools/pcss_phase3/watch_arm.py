"""Watch an already-started authorized H200 arm and archive its terminal evidence."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from .archive_index import publish

REMOTE = """
from pathlib import Path
import json, os, sys
root = Path(sys.argv[1])
arm = sys.argv[2]
owned = root / "formal" / arm
def read(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
def last(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        length=stream.seek(0,2)
        stream.seek(max(0,length-32768))
        body=stream.read().splitlines()
    for line in reversed(body):
        try:
            x=json.loads(line)
            if "step" in x:
                return {k:x[k] for k in ("epoch","step") if k in x}
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return None
control=root/"LAUNCH_EXIT.txt"
pid_file=root/"SUPERVISOR.pid"
status={"base":str(root),"arm":arm,"run_closed":control.is_file(),
        "exit":int(control.read_text()) if control.is_file() else None,
        "supervisor_alive":(Path("/proc")/pid_file.read_text().strip()).is_dir() if pid_file.is_file() else None,
        "smoke":(root/"SMOKE_PASS.json").is_file(),"formal":owned.is_dir(),
        "last_epoch":last(owned/"epochs.jsonl"),"last_step":last(owned/"steps.jsonl"),
        "done":read(owned/"DONE.json"),
        "hold":read(owned/"HOLD.json") or read(root/"smoke"/arm/"HOLD.json")}
print(json.dumps(status,ensure_ascii=True))
"""


def monitor(args):
    require_base = re.fullmatch(r"/root/p3h200_[a-z0-9_]+", args.base)
    if not require_base:
        raise ValueError("Use the independent Phase 3 run base")
    archive = args.output.resolve(strict=True)
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
           "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=yes",
           "-o", f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    command = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - " + \
              " ".join(map(shlex.quote, (args.base, args.arm)))
    logs = archive / f"watch-{args.arm}"
    logs.mkdir(exist_ok=False)
    signature = None
    with (logs / "watch.jsonl").open("x", encoding="utf-8", newline="\n") as journal:
        def write(row):
            journal.write(json.dumps(row, ensure_ascii=True) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        while True:
            try:
                result = subprocess.run(ssh + [command], input=REMOTE, text=True, encoding="utf-8",
                                        capture_output=True, timeout=30, check=True)
                status = json.loads(result.stdout)
                epoch = (status["last_epoch"] or {}).get("epoch", 0)
                identity = (status["smoke"], status["formal"], epoch//5, status["run_closed"], bool(status["hold"]))
                write(status)
                if identity != signature:
                    summary = {k: status[k] for k in ("smoke", "formal", "last_epoch", "last_step", "run_closed", "exit")}
                    print(json.dumps(summary), flush=True)
                    signature = identity
                if status["run_closed"]:
                    break
                if status["supervisor_alive"] is False:
                    raise RuntimeError("Supervisor disappeared without a terminal launch receipt")
            except (subprocess.SubprocessError, json.JSONDecodeError) as error:
                write({"connection_retry": str(error)})
            time.sleep(args.interval)
    if not status["formal"] or not (status["done"] or status["hold"]):
        raise RuntimeError("Arm did not leave a formal terminal receipt. Preserve the isolated attempt.")
    for attempt in range(1, 9):
        name = f"formal-{args.arm}" + ("" if attempt == 1 else f"-attempt-{attempt:02d}")
        wrapper = archive / name
        receipt_file = wrapper / "VERIFIED.json"
        if receipt_file.exists():
            receipt = json.loads(receipt_file.read_bytes())
            if receipt["status"] != "VERIFIED" or receipt["server_base"] != args.base:
                raise ValueError("Existing terminal archive belongs to another run")
            members = json.loads((wrapper / "REMOTE_INVENTORY.json").read_bytes())["members"]
            publish(args.index_root, wrapper, receipt, members)
            return
        if wrapper.exists():
            continue
        argv = [sys.executable, "-B", "-m", "tools.pcss_phase3.archive_arm", "--host-key-alias", args.host_key_alias,
                "--base", args.base, "--stage", "formal", "--arm", args.arm, "--output", str(archive),
                "--index-root", str(args.index_root), "--attempt", str(attempt)]
        with (logs / f"archive-attempt-{attempt:02d}.log").open("xb") as diagnostics:
            result = subprocess.run(argv, stdout=diagnostics, stderr=subprocess.STDOUT, check=False)
        if result.returncode == 0:
            print(f"Verified archive at {wrapper}", flush=True)
            return
        # A complete transfer and failed registry publish can be retried from local bytes.
        if receipt_file.exists():
            receipt = json.loads(receipt_file.read_bytes())
            members = json.loads((wrapper / "REMOTE_INVENTORY.json").read_bytes())["members"]
            publish(args.index_root, wrapper, receipt, members)
            return
        time.sleep(args.interval)
    raise RuntimeError("No formal archive could be verified; retain server outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--arm", choices=("j0", "c5"), required=True)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--index-root", required=True, type=Path)
    parser.add_argument("--interval", default=60, type=int)
    monitor(parser.parse_args())
