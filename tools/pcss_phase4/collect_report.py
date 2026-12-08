"""Stream the terminal Phase 4 report to Windows and verify exact server members."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile

from tools.pcss_phase3.archive_index import publish
from tools.pcss_phase3.archive_arm import sha_file, write_json

INVENTORY = """
import hashlib, json, stat, sys
from pathlib import Path

base = Path(sys.argv[1])
assert base.resolve(strict=True) == base
assert (base / "EXIT_CODE").read_text().strip() == "0", "Phase 4 report is not complete"
results = base / "results"
paths = sorted([*results.iterdir(), *(base / n for n in
               ("START_TIME", "END_TIME", "EXIT_CODE", "stdout.log", "stderr.log", "DEPLOYMENT.json"))])
rows = []
for path in paths:
    s = path.lstat()
    assert stat.S_ISREG(s.st_mode) and path.resolve(strict=True) == path
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert path.stat().st_mtime_ns == s.st_mtime_ns and path.stat().st_size == s.st_size
    rows.append(dict(member=path.relative_to(base).as_posix(), server_path=path.as_posix(),
                     bytes=s.st_size, sha256=sha, mode=oct(stat.S_IMODE(s.st_mode)),
                     uid=s.st_uid, gid=s.st_gid, mtime_ns=s.st_mtime_ns,
                     inode=s.st_ino, device=s.st_dev, nlink=s.st_nlink))
print(json.dumps(rows, ensure_ascii=True))
"""


def collect(args):
    if not re.fullmatch(r"/root/p4report_[a-z0-9_]+", args.base):
        raise ValueError("Expected the isolated Phase 4 report root")
    base = shlex.quote(args.base)
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
           "-o", f"HostKeyAlias={args.host_key_alias}", "borescope7"]
    command = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B - " + base
    source_bytes = subprocess.check_output(ssh + [command], input=INVENTORY.encode(), timeout=60)
    rows = json.loads(source_bytes)
    indexed = {r["member"]: r for r in rows}
    if len(indexed) != len(rows) or "results/summary.json" not in indexed or "results/SHA256SUMS" not in indexed:
        raise ValueError("Terminal report inventory is incomplete")
    for member, row in indexed.items():
        path = PurePosixPath(member)
        if (path.is_absolute() or ".." in path.parts or str(path) != member or "\x00" in member
                or row["server_path"] != args.base + "/" + member):
            raise ValueError("Report path not bound to the isolated results root")
        if path.parts[0] != "results" and member not in (
                "START_TIME", "END_TIME", "EXIT_CODE", "stdout.log", "stderr.log", "DEPLOYMENT.json"):
            raise ValueError("Unexpected report control path")
    out = args.output.resolve(strict=True) / ("report" if args.attempt == 1 else f"report-attempt-{args.attempt:02d}")
    out.mkdir(exist_ok=False)
    inventory = {"base": args.base, "stage": "results", "members": rows}
    source_bytes = (json.dumps(inventory,ensure_ascii=True)+"\n").encode("utf-8")
    (out / "REMOTE_INVENTORY.json").write_bytes(source_bytes)
    blob = out / "evidence.tar.gz"
    names = "".join(member + "\x00" for member in indexed).encode()
    script = f"set -euo pipefail; cd {base}; tar --null --verbatim-files-from -T - -cf - | gzip -1"
    with blob.open("xb") as sink, (out / "transfer.stderr.log").open("xb") as err:
        subprocess.run(ssh + [script], input=names, stdout=sink, stderr=err, check=True, timeout=600)
    materialized = out / "extracted"
    materialized.mkdir()
    seen = set()
    with tarfile.open(blob, "r|gz") as package:
        for item in package:
            if item.name not in indexed or not item.isfile() or item.name in seen:
                raise ValueError("Unknown or duplicate report archive member")
            row = indexed[item.name]
            with package.extractfile(item) as read:
                data = read.read()
            if len(data) != item.size or item.size != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Report member bytes disagree: " + item.name)
            path = materialized / item.name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
            seen.add(item.name)
    if len(seen) != len(indexed):
        raise ValueError("Archive omitted report members")
    receipt = {"status": "VERIFIED", "stage": "results", "server_base": args.base, "archive": blob.name,
               "sha256": sha_file(blob), "member_count": len(rows), "archive_bytes": blob.stat().st_size,
               "uncompressed_bytes": sum(row["bytes"] for row in rows),
               "remote_inventory_sha256": hashlib.sha256(source_bytes).hexdigest()}
    write_json(out / "VERIFIED.json", receipt)
    publish(args.index_root, out, receipt, rows)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    collect(parser.parse_args())
