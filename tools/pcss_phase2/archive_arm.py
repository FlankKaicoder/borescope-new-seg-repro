"""Stream, verify and retain a terminal Phase 2 arm on the Windows archive disk."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile


ARMS = ("c0", "c1", "c2", "c3", "c4")


def checked_name(name, arm):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    if path.parts[0] not in (arm, f"{arm}.stdout.log", f"{arm}.stderr.log"):
        raise ValueError(f"Archive escaped {arm}: {name}")
    return path.as_posix()


def execute(args):
    arm = args.arm
    if not re.fullmatch(r"/root/p2h200_[a-z0-9_]+", args.base):
        raise ValueError("Expected the independent Phase 2 server base")
    if not args.output.is_dir():
        raise ValueError("Expected the existing Phase 2 archive directory")
    out = args.output / f"{args.stage}-{arm}"
    out.mkdir(exist_ok=False)
    root = shlex.quote(f"{args.base}/{args.stage}")
    armq = shlex.quote(arm)
    terminal = f"(test -f {armq}/DONE.json || test -f {armq}/HOLD.json)"
    env = f"set -euo pipefail; cd {root}; {terminal}; "
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", f"HostKeyAlias={args.host_key_alias}", args.host]
    files = f"{armq} {armq}.stdout.log {armq}.stderr.log"
    inventory = (f"find {files} \\( -path {armq}/runtime -o -path {armq}/val_runtime"
                 f" -o -path '{arm}/ipc_*' \\) -prune -o -type f -print0 | sort -z | xargs -0 sha256sum")
    manifest = subprocess.check_output([*ssh, env + inventory], timeout=300)
    expected = {}
    for line in manifest.decode("utf-8").splitlines():
        sha, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or checked_name(name, arm) in expected:
            raise ValueError("Malformed or duplicate remote member hash")
        expected[name] = sha
    (out / "REMOTE_SHA256SUMS").write_bytes(manifest)
    if not expected or not ({f"{arm}/DONE.json", f"{arm}/HOLD.json"} & set(expected)):
        raise ValueError("No completed or held arm")
    archive = out / "evidence.tar.gz"
    cmd = (env + f"tar --exclude={armq}/runtime --exclude={armq}/val_runtime"
           f" --exclude='{arm}/ipc_*' -cf - {files} | gzip -1")
    with archive.open("xb") as sink, (out / "transfer.stderr.log").open("xb") as diagnostics:
        subprocess.run([*ssh, cmd], stdout=sink, stderr=diagnostics, check=True)
        sink.flush()
        os.fsync(sink.fileno())
    seen = {}
    with tarfile.open(archive, mode="r|gz") as bundle:
        for item in bundle:
            name = checked_name(item.name, arm)
            if item.isdir():
                continue
            if not item.isfile() or name not in expected or name in seen:
                raise ValueError(f"Unexpected archive member: {name}")
            with bundle.extractfile(item) as stream:
                observed = hashlib.file_digest(stream, "sha256").hexdigest()
            if observed != expected[name]:
                raise ValueError(f"Archive member SHA256 differs: {name}")
            seen[name] = item.size
    if set(seen) != set(expected):
        raise ValueError("Archive omitted expected regular files")
    with archive.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"arm": arm, "stage": args.stage, "status": "VERIFIED", "archive": archive.name,
               "sha256": archive_sha, "archive_bytes": archive.stat().st_size,
               "member_count": len(seen), "uncompressed_bytes": sum(seen.values()),
               "remote_member_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
               "checkpoint_pt_members": sum(name.startswith(f"{arm}/checkpoints/") and name.endswith(".pt")
                                            for name in seen)}
    with (out / "VERIFIED.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    execute(parser.parse_args())
