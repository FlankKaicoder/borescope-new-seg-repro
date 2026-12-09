"""Verify and stream one sealed Phase 5 ONNX or paper output to Windows."""
import argparse
from base64 import b64decode
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile

from tools.pcss_phase3.archive_arm import sha_file, write_json
from tools.pcss_phase3.archive_index import publish


MEMBERS = {
    "onnx": ("ONNX_PARITY.json", "model.onnx"),
    "paper": ("PAPER_VAL.json", "SHA256SUMS", "val_curves.csv", "val_pr_f1.png", "val_pr_f1.pdf",
              "val_box_confusion.csv", "val_box_confusion.png", "val_box_confusion.pdf"),
}
CONTROLS = {"onnx": ("ONNX_PARITY.json",), "paper": ("PAPER_VAL.json", "SHA256SUMS")}
SHA256 = re.compile(r"[0-9a-f]{64}")
EAGER_LIMIT = 64 * 1024**2
BLOCK = 1024**2

INVENTORY = r"""
from base64 import b64encode
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

base = Path(sys.argv[1])
files = sys.argv[2:]
if base.resolve(strict=True) != base or not base.is_dir():
    raise ValueError("Supplement base is not a canonical directory")

def stamp(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_nlink, s.st_mtime_ns, s.st_ctime_ns

def inventory(leaf):
    if Path(leaf).name != leaf or leaf in (".", ".."):
        raise ValueError("Unexpected supplement path")
    path = base / leaf
    initial = path.lstat()
    if path.resolve(strict=True) != path or not stat.S_ISREG(initial.st_mode) or initial.st_nlink != 1:
        raise ValueError(f"Supplement member is not an independent regular file: {leaf}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if initial.st_size <= 0:
            raise ValueError(f"Supplement member is empty: {leaf}")
        if leaf.endswith(".json") or leaf == "SHA256SUMS":
            content = stream.read(1024**2 + 1)
            if len(content) != opened.st_size or len(content) > 1024**2:
                raise ValueError(f"Invalid supplement control length: {leaf}")
            controls[leaf] = b64encode(content).decode("ascii")
            sha = hashlib.sha256(content).hexdigest()
        else:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        finish = os.fstat(stream.fileno())
    if not stamp(initial) == stamp(opened) == stamp(finish) == stamp(path.lstat()):
        raise ValueError(f"Supplement member changed during inventory: {leaf}")
    return {"member":leaf, "server_path":path.as_posix(), "bytes":initial.st_size, "sha256":sha,
            "mode":oct(stat.S_IMODE(initial.st_mode)), "uid":initial.st_uid, "gid":initial.st_gid,
            "mtime_ns":initial.st_mtime_ns, "ctime_ns":initial.st_ctime_ns,
            "device":initial.st_dev, "inode":initial.st_ino, "nlink":initial.st_nlink}

controls = {}
rows = [inventory(name) for name in files]
print(json.dumps({"base":base.as_posix(), "members":rows, "controls":controls}, ensure_ascii=True))
"""


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def kind_for(base):
    match = re.fullmatch(r"/root/p5(onnx|paper)_[a-z0-9_]+", base)
    require(match is not None, "Expected an independent /root/p5onnx_ or /root/p5paper_ output root")
    return match[1]


def verify_inventory(source, base, kind):
    data = json.loads(source)
    rows = data["members"]
    require(data["base"] == base
            and tuple(row["member"] for row in rows) == MEMBERS[kind]
            and set(data["controls"]) == set(CONTROLS[kind]), "Remote inventory differs from the exact supplement scope")
    for row in rows:
        name = row["member"]
        require(row["server_path"] == f"{base}/{name}" and SHA256.fullmatch(row["sha256"])
                and all(type(row[key]) is int for key in ("bytes", "uid", "gid", "mtime_ns", "ctime_ns", "device", "inode", "nlink"))
                and row["bytes"] > 0 and row["nlink"] == 1
                and re.fullmatch(r"0o[0-7]{1,4}", row["mode"]),
                f"Invalid exact member identity: {name}")
    indexed = {row["member"]: row for row in rows}
    controls = {name: b64decode(blob, validate=True) for name, blob in data["controls"].items()}
    for name, value in controls.items():
        row = indexed[name]
        require((len(value), hashlib.sha256(value).hexdigest()) == (row["bytes"], row["sha256"]),
                f"Remote seal bytes disagree with their inventory: {name}")
    validate_seal(kind, controls, indexed)
    return indexed


def validate_seal(kind, controls, indexed):
    seal = json.loads(controls[CONTROLS[kind][0]])
    require(seal["status"] == "PASS", f"Phase 5 {kind} output is not sealed PASS")
    if kind == "onnx":
        artifact = seal["onnx"]
        require(seal["schema"] == "PCSS_PHASE5_ONNX_PARITY_V1"
                and seal["comparison"]["tensor_parity"] is True
                and (artifact["file"], artifact["bytes"], artifact["sha256"])
                == ("model.onnx", indexed["model.onnx"]["bytes"], indexed["model.onnx"]["sha256"]),
                "ONNX PASS does not bind the exact model.onnx member")
        return
    require(seal["schema"] == "PCSS_PHASE5_PAPER_VAL_V1" and seal["split"] == "VAL"
            and (seal["seed"], seal["images"], seal["instances"]) == (42, 154, 296)
            and seal["role"] == "MASTER" and seal["val_passes"] == 1 and seal["train_accesses"] == seal["TEST"] == 0
            and seal["raw_val_imagery_written"] is False, "Paper PASS does not attest the expected aggregate-only VAL replay")
    expected = {}
    for line in controls["SHA256SUMS"].decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(SHA256.fullmatch(digest) and name not in expected, "Malformed or duplicate paper seal member")
        expected[name] = digest
    require(expected == {name: row["sha256"] for name, row in indexed.items() if name != "SHA256SUMS"},
            "Paper SHA256SUMS does not bind all exact aggregate outputs and only those outputs")


def verify_and_materialize(package_path, output, expected, kind):
    """Verify raw tar identity before passing the package to the archive index."""
    output.mkdir(exist_ok=False)
    seen, materialized = set(), []
    eager = sum(row["bytes"] for row in expected.values()) <= EAGER_LIMIT
    with tarfile.open(package_path, "r|gz") as package:
        for member in package:
            row = expected.get(member.name)
            require(row is not None and member.name not in seen and member.isfile()
                    and member.size == row["bytes"] and member.mode == int(row["mode"], 8)
                    and (member.uid, member.gid, int(member.mtime)) == (row["uid"], row["gid"], row["mtime_ns"] // 10**9),
                    f"Unexpected, duplicated or changed supplemental tar member: {member.name}")
            seen.add(member.name)
            body = package.extractfile(member)
            require(body is not None, f"Unreadable supplemental tar member: {member.name}")
            capture = eager or member.name in CONTROLS[kind]
            destination = (output / member.name).open("xb") if capture else None
            code, size = hashlib.sha256(), 0
            try:
                with body:
                    for block in iter(lambda: body.read(BLOCK), b""):
                        code.update(block)
                        size += len(block)
                        if destination:
                            destination.write(block)
                require((code.hexdigest(), size) == (row["sha256"], row["bytes"]),
                        f"Supplemental tar bytes changed: {member.name}")
                if destination:
                    destination.flush()
                    os.fsync(destination.fileno())
                    materialized.append(member.name)
            finally:
                if destination:
                    destination.close()
    require(seen == set(expected), "Supplemental archive omitted expected members")
    validate_seal(kind, {name: (output / name).read_bytes() for name in CONTROLS[kind]}, expected)
    return sorted(materialized)


def collect(args):
    kind = kind_for(args.base)
    require(args.attempt >= 1, "Transfer attempt number must be positive")
    run = PurePosixPath(args.base).name
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", f"HostKeyAlias={args.host_key_alias}",
           "borescope7"]
    base = shlex.quote(args.base)
    names = " ".join(map(shlex.quote, MEMBERS[kind]))
    python = "/root/autodl-tmp/borescope-new-seg-repro/.venv/bin/python -B -"
    raw = subprocess.check_output(ssh + [f"{python} {base} {names}"], input=INVENTORY.encode(), timeout=120)
    members = verify_inventory(raw, args.base, kind)
    suffix = "" if args.attempt == 1 else f"-attempt-{args.attempt:02d}"
    output = args.output.resolve(strict=True) / (run + suffix)
    output.mkdir(exist_ok=False)
    inventory = output / "REMOTE_INVENTORY.json"
    with inventory.open("xb") as stream:
        stream.write(raw)
    manifest = output / "REMOTE_SHA256SUMS"
    with manifest.open("x", encoding="utf-8", newline="\n") as stream:
        for row in members.values():
            stream.write(f"{row['sha256']}  {row['member']}\n")
    package = output / "evidence.tar.gz"
    command = f"set -euo pipefail; cd {base}; tar --no-recursion --null --verbatim-files-from -T - -cf - | gzip -1"
    selection = b"".join(name.encode() + b"\0" for name in members)
    with package.open("xb") as sink, (output / "transfer.stderr.log").open("xb") as errors:
        subprocess.run(ssh + [command], input=selection, stdout=sink, stderr=errors, check=True, timeout=600)
        sink.flush()
        os.fsync(sink.fileno())
    extracted = verify_and_materialize(package, output / "extracted", members, kind)
    seal = CONTROLS[kind][0]
    receipt = {"status": "VERIFIED", "kind": kind, "stage": run, "server_base": "/root",
               "actual_run_base": args.base, "archive": package.name,
               "sha256": sha_file(package), "archive_bytes": package.stat().st_size, "member_count": len(members),
               "uncompressed_bytes": sum(row["bytes"] for row in members.values()),
               "remote_inventory_sha256": sha_file(inventory), "remote_member_manifest_sha256": sha_file(manifest),
               "source_seal": seal, "source_seal_sha256": members[seal]["sha256"], "materialized_members": extracted,
               "server_archive_created": False, "server_files_removed": 0}
    write_json(output / "VERIFIED.json", receipt)
    publish(args.index_root, output, receipt, members.values())
    print(json.dumps(receipt), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True, help="Independent /root/p5onnx_ or /root/p5paper_ output")
    cli.add_argument("--host-key-alias", required=True)
    cli.add_argument("--output", type=Path, required=True, help="Existing Windows archive root")
    cli.add_argument("--index-root", type=Path, required=True)
    cli.add_argument("--attempt", type=int, default=1)
    collect(cli.parse_args())


if __name__ == "__main__":
    main()
