"""Stream one terminal Phase 3 arm to an independent Windows archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

from tools.pcss_phase2.archive_arm import checked_name
from .archive_index import publish


ARMS = ("j0", "c5")
SOURCE = r"""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import stat
import sys

base, stage, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
root, prefix = base / stage, base / stage / arm
if root.resolve(strict=True) != root or prefix.resolve(strict=True) != prefix:
    raise ValueError("Arm path escaped the independent run")
terminal = [prefix / name for name in ("DONE.json", "HOLD.json") if (prefix / name).is_file()]
if len(terminal) != 1:
    raise ValueError("An unambiguous terminal arm is required before transfer")
status = json.loads(terminal[0].read_bytes())
if stage == "formal" and not (base / "LAUNCH_EXIT.txt").is_file():
    raise ValueError("Formal wrapper has not closed")
if status["arm"] != arm or status.get("stage", stage) != stage:
    raise ValueError("Terminal receipt arm or stage differs")
complete = terminal[0].name == "DONE.json"
if complete and status["status"] != "TRAIN_COMPLETE":
    raise ValueError("DONE did not attest a completed arm")
if complete and stage == "formal" and not (
    status.get("effective_updates") == 4200 and status.get("val_passes") == 160
    and status.get("TEST") == 0 and status.get("amp_skips") == 0
):
    raise ValueError("Formal DONE counts differ")
files = [root / f"{arm}.{suffix}.log" for suffix in ("stdout", "stderr")]
for folder, directories, leafs in os.walk(prefix, followlinks=False):
    directories[:] = sorted(d for d in directories if not (
        folder == str(prefix) and (d in {"runtime", "val_runtime"} or d.startswith("ipc_"))
    ))
    if any((Path(folder) / d).is_symlink() for d in directories):
        raise ValueError("Unexpected symlink in arm evidence")
    files.extend(Path(folder) / leaf for leaf in leafs)
def details(path):
    if path.resolve(strict=True) != path:
        raise ValueError("An evidence path resolves outside its recorded identity")
    begin = path.stat()
    if not stat.S_ISREG(begin.st_mode):
        raise ValueError("Encountered a nonregular evidence file")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        end = os.fstat(stream.fileno())
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_nlink, info.st_mtime_ns, info.st_ctime_ns
    if identity(end) != identity(begin) or identity(path.stat()) != identity(begin):
        raise ValueError("Arm file changed while inventoried")
    return {"member": path.relative_to(root).as_posix(), "server_path": path.as_posix(), "bytes": begin.st_size,
            "sha256": digest, "mode": oct(stat.S_IMODE(begin.st_mode)), "uid": begin.st_uid, "gid": begin.st_gid,
            "mtime_ns": begin.st_mtime_ns, "inode": begin.st_ino, "device": begin.st_dev, "nlink": begin.st_nlink}
members = [details(path) for path in sorted(files)]
if complete and stage == "formal":
    check = {m["member"] for m in members if m["member"].startswith(f"{arm}/checkpoints/") and m["member"].endswith(".pt")}
    val = {m["member"] for m in members if m["member"].startswith(f"{arm}/val/validation_")}
    if check != {f"{arm}/checkpoints/E{epoch:03d}.pt" for epoch in range(0, 201, 5)} or len(val) != 160:
        raise ValueError("Committed checkpoint or VAL file counts differ")
controls = {}
for leaf in ("CONFIG.json", "SMOKE_PASS.json", "SMOKE_EXIT.json", "FORMAL_EXIT.json", "LAUNCH_EXIT.txt",
             "LAUNCH_START.txt", "LAUNCH_END.txt", "LAUNCH_INPUT_CHECK.txt", "C5_ADMISSION.json"):
    path = base / leaf
    if path.is_file() and path.resolve(strict=True) == path:
        controls[leaf] = path.read_bytes().hex()
print(json.dumps({"base": base.as_posix(), "stage": stage, "arm": arm, "complete": complete,
                  "terminal": terminal[0].name, "run_controls_hex": controls,
                  "inventoried_at": datetime.now().astimezone().isoformat(), "members": members}, ensure_ascii=False))
"""


def write_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_archive(archive, inventory):
    arm = inventory["arm"]
    expected = {item["member"]: item for item in inventory["members"]}
    if not expected or len(expected) != len(inventory["members"]):
        raise ValueError("Archive member inventory was empty or duplicated")
    seen = set()
    with tarfile.open(archive, mode="r|gz", bufsize=1024 * 1024) as bundle:
        for item in bundle:
            name = checked_name(item.name, arm)
            if not item.isfile() or name not in expected or name in seen:
                raise ValueError(f"Unexpected or duplicate archive member: {name}")
            member = expected[name]
            body = bundle.extractfile(item)
            if body is None or item.size != member["bytes"]:
                raise ValueError(f"Archive member size/readability differs: {name}")
            with body:
                digest = hashlib.file_digest(body, "sha256").hexdigest()
            if digest != member["sha256"]:
                raise ValueError(f"Archive member SHA256 differs: {name}")
            seen.add(name)
    if seen != set(expected):
        raise ValueError("Archive omitted expected regular files")
    return expected


def run(args):
    if not re.fullmatch(r"/root/p3h200_[a-z0-9_]+", args.base):
        raise ValueError("Expected an independent Phase 3 server base")
    if args.attempt < 1:
        raise ValueError("Attempt number must be positive")
    out = args.output.resolve(strict=True) / (f"{args.stage}-{args.arm}" + (
        "" if args.attempt == 1 else f"-attempt-{args.attempt:02d}"))
    out.mkdir(exist_ok=False)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
           "-o", f"HostKeyAlias={args.host_key_alias}", args.host]
    remote = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - "
    invocation = remote + " ".join(map(shlex.quote, (args.base, args.stage, args.arm)))
    inventory_raw = subprocess.check_output([*ssh, invocation], input=SOURCE.encode(), timeout=300)
    inventory = json.loads(inventory_raw)
    if (inventory["base"], inventory["stage"], inventory["arm"]) != (args.base, args.stage, args.arm):
        raise ValueError("Returned archive inventory belongs to another arm")
    with (out / "REMOTE_INVENTORY.json").open("xb") as dst:
        dst.write(inventory_raw)
    expected = {}
    with (out / "REMOTE_SHA256SUMS").open("x", encoding="utf-8", newline="\n") as manifest:
        for record in inventory["members"]:
            name = checked_name(record["member"], args.arm)
            if name in expected or "\n" in name or "\0" in name or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
                raise ValueError("Malformed or duplicate remote member identity")
            if record["server_path"] != f"{args.base}/{args.stage}/{name}":
                raise ValueError("Archive original path differs from its exact contained member")
            expected[name] = record
            manifest.write(f"{record['sha256']}  {name}\n")
    control_dir = out / "run-controls"
    control_dir.mkdir()
    for leaf, encoded in inventory["run_controls_hex"].items():
        if not re.fullmatch(r"[A-Z0-9_]+\.(json|txt)", leaf):
            raise ValueError("Unexpected run-control leaf")
        with (control_dir / leaf).open("xb") as stream:
            stream.write(bytes.fromhex(encoded))
    archive = out / "evidence.tar.gz"
    root = shlex.quote(args.base + "/" + args.stage)
    cmd = f"set -euo pipefail; cd {root}; tar --null --verbatim-files-from -T - -cf - | gzip -1"
    names = "".join(name + "\0" for name in expected).encode("utf-8")
    with archive.open("xb") as sink, (out / "transfer.stderr.log").open("xb") as diagnostics:
        subprocess.run([*ssh, cmd], input=names, stdout=sink, stderr=diagnostics, check=True, timeout=1800)
        sink.flush()
        os.fsync(sink.fileno())
    members = verify_archive(archive, inventory)
    receipt = {
        "arm": args.arm, "stage": args.stage, "server_base": args.base, "run_status": inventory["terminal"],
        "status": "VERIFIED", "archive": archive.name, "sha256": sha_file(archive),
        "archive_bytes": archive.stat().st_size, "member_count": len(members),
        "uncompressed_bytes": sum(member["bytes"] for member in members.values()),
        "remote_member_manifest_sha256": sha_file(out / "REMOTE_SHA256SUMS"),
        "remote_inventory_sha256": sha_file(out / "REMOTE_INVENTORY.json"),
        "checkpoint_pt_members": sum("/checkpoints/" in name and name.endswith(".pt") for name in members),
        "server_files_removed": 0, "server_archive_created": False,
    }
    write_json(out / "VERIFIED.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    if args.index_root:
        publish(args.index_root, out, receipt, members.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="borescope7")
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--stage", choices=("smoke", "formal"), default="formal")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", required=True, type=Path, help="Existing experiment archive root")
    parser.add_argument("--index-root", type=Path, help="Existing global archive root for index.csv and files.csv")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
