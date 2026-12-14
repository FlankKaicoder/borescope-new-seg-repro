"""Stage the exact 36 Phase 5 TRAIN fixtures. All server files stay RESIDENT."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

from supplement_pch import (
    BASE, ROOTS, REMOTE_ASSERTIONS, save_bytes, save_json, sha_file, stage_rows,
    verify_integrity,
)

EPOCHS = {0: [13, 21], 5: [106], 16: [355], 98: [2060]}
STEPS = sorted(step for group in EPOCHS.values() for step in group)
NAMES = ([f"U{step:04d}.packet" for step in STEPS]
         + [f"epoch_{epoch:03d}_fixture.json" for epoch in EPOCHS])
REMOTE = REMOTE_ASSERTIONS + f"""
roots = {ROOTS!r}
epochs = {EPOCHS!r}
steps = {STEPS!r}
names = {NAMES!r}
""" + r'''
import gzip
import tarfile

rows = []
for root in roots:
    base = Path(root)
    receipt = base / "FIXTURES.json"
    regular(receipt)
    manifest = json.loads(receipt.read_bytes())
    check(manifest["TEST"] == manifest["updates"] == 0 and manifest["status"] == "PASS"
          and set(manifest["steps"]) == set(map(str, steps)), "Unexpected run receipt")
    for name in names:
        p = base / "fixtures/pcss" / name
        info = stamp(regular(p))
        check(info["nlink"] == 1, "Shared object")
        with exact_open(p) as f:
            check(stamp(os.fstat(f.fileno())) == info, "Changed file identity")
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        if name.endswith(".packet"):
            key = str(int(name[1:5]))
            expected = manifest["steps"][key]
            check((expected["file"], expected["bytes"], expected["sha256"]) ==
                  (name, info["bytes"], checksum), "Packet differs from root receipt")
        else:
            epoch = int(name[6:9])
            fixture = json.loads(p.read_bytes())
            check(fixture["kind"] == "TRAIN_ONLY_STATIC_DIAGNOSTICS"
                  and fixture["epoch"] == epoch and fixture["steps"] == epochs[epoch]
                  and fixture["updates"] == 0, "TRAIN fixture mismatch")
        check(stamp(regular(p)) == info, "Source changed while hashing")
        rows.append(dict(info, server_path=str(p), member=str(p)[1:],
                         sha256=checksum, receipt_sha256=digest(receipt)))

if sys.argv[1] == "audit":
    print(json.dumps(rows))
elif sys.argv[1] == "archive":
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", compresslevel=1) as out:
        with tarfile.open(mode="w|", fileobj=out, bufsize=1024*1024) as bundle:
            for row in rows:
                p = Path(row["server_path"])
                info = tarfile.TarInfo(row["member"])
                info.size, info.mode = row["bytes"], int(row["mode"], 8)
                info.uid, info.gid = row["uid"], row["gid"]
                info.mtime = row["mtime_ns"] // 10**9
                with exact_open(p) as f:
                    check(stamp(os.fstat(f.fileno())) == stamp(regular(p)), "Changed source")
                    bundle.addfile(info, f)
                print("Streamed", p, file=sys.stderr, flush=True)
'''


def run(root, destination, alias):
    root = root.resolve(strict=True)
    destination = destination.resolve()
    destination.relative_to(root)
    if not all(base.startswith(BASE) for base in ROOTS):
        raise ValueError("Unexpected source roots")
    targets = {base + "/fixtures/pcss/" + name for name in NAMES for base in ROOTS}
    with (root / "files.csv").open(encoding="utf-8-sig", newline="") as index:
        if any(row["server_path"] in targets for row in csv.DictReader(index)):
            raise ValueError("Already indexed")
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "UpdateHostKeys=no", "-o", "ServerAliveInterval=15",
           "-o", "HostKeyAlias=" + alias, "borescope7"]

    def call(mode, stdout=subprocess.PIPE, stderr=None):
        return subprocess.run(ssh + ["/root/miniconda3/bin/python -B - " + mode],
                              input=REMOTE.encode(), stdout=stdout, stderr=stderr,
                              check=True, timeout=3600).stdout

    before = json.loads(call("audit"))
    if len(before) != 36 or {r["server_path"] for r in before} != targets:
        raise ValueError("Incomplete fixture source set")
    destination.mkdir(parents=True, exist_ok=False)
    save_json(destination / "REMOTE_INVENTORY.json", {"members": before})
    archive = destination / "phase5-train-fixtures.tar.gz"
    print("36 exact sources verified, starting transfer", flush=True)
    with archive.open("xb") as out, (destination / "transfer.stderr.log").open("xb") as err:
        call("archive", out, err)
    if before != json.loads(call("audit")):
        raise ValueError("Source changed after transfer")
    verify_integrity(archive, before)
    save_bytes(destination / "REMOTE_SHA256SUMS",
               "".join(f"{r['sha256']}  {r['member']}\n" for r in before).encode())
    receipt = dict(status="VERIFIED", archive=archive.name, sha256=sha_file(archive),
                   member_count=len(before), uncompressed_bytes=sum(r["bytes"] for r in before),
                   archive_bytes=archive.stat().st_size, server_roots=ROOTS, server_files_removed=0,
                   server_archive_created=False, resident_files=len(before),
                   remote_inventory_sha256=sha_file(destination / "REMOTE_INVENTORY.json"),
                   sha_manifest_sha256=sha_file(destination / "REMOTE_SHA256SUMS"))
    save_json(destination / "VERIFIED.json", receipt)
    stage_rows(root, destination, receipt, before, kind="protected-train-fixtures")
    save_bytes(destination / "SHA256SUMS", "".join(
        f"{sha_file(p)}  {p.name}\n" for p in sorted(destination.iterdir()) if p.is_file()).encode())
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--host-key-alias", required=True)
    args = parser.parse_args()
    run(args.root, args.destination, args.host_key_alias)
