"""Register a verified Phase 3 package in the two Windows archive indexes."""
from contextlib import contextmanager
import argparse
import csv
import hashlib
from io import BytesIO, StringIO, TextIOWrapper
import json
import os
from pathlib import Path
from uuid import uuid4


@contextmanager
def index_lock(root):
    with (root / ".pcss-index-update.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def row_strings(row):
    return {key: str(value) for key, value in row.items()}


def revised_index(path, archive_key, archive_name, rows):
    raw = path.read_bytes()
    with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as text:
        reader = csv.DictReader(text)
        header = reader.fieldnames
        published = [row for row in reader if row[archive_key] == archive_name]
    if not header or {key for row in rows for key in row} != set(header):
        raise ValueError(f"Unexpected global archive index schema: {path}")
    if published:
        expected = {tuple(row[key] for key in header) for row in map(row_strings, rows)}
        seen = {tuple(row[key] for key in header) for row in published}
        if len(published) != len(rows) or seen != expected:
            raise ValueError(f"Conflicting existing archive index rows: {archive_name}")
        return raw, raw
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"Global archive index has an unterminated final record: {path}")
    line = "\r\n" if b"\r\n" in raw[:300] else "\n"
    buffer = StringIO()
    csv.DictWriter(buffer, fieldnames=header, lineterminator=line).writerows(rows)
    return raw, raw + buffer.getvalue().encode("utf-8")


def replace_if_stable(path, original, updated):
    if original == updated:
        return
    temp = path.with_name(f".{path.name}.phase3-{uuid4().hex}.part")
    with temp.open("xb") as output:
        output.write(updated)
        output.flush()
        os.fsync(output.fileno())
    if path.read_bytes() != original:
        raise ValueError(f"Global index changed outside the publishing lock: {path}")
    os.replace(temp, path)


def publish(root, output, receipt, members):
    root = root.resolve(strict=True)
    output = output.resolve(strict=True)
    archive = output / receipt["archive"]
    archive_name = archive.relative_to(root).as_posix()
    experiment = output.parent.relative_to(root).as_posix()
    if receipt["status"] != "VERIFIED" or not (output / "VERIFIED.json").is_file():
        raise ValueError("No verified package available for publication")
    members = sorted(members, key=lambda m: m["server_path"])
    if not members or len(members) != receipt["member_count"]:
        raise ValueError("Verified member count differs from archive index")
    file_rows = [{
        "server_path": m["server_path"], "archive": archive_name, "member": m["member"], "kind": "file",
        **{key: m[key] for key in ("bytes", "sha256", "mode", "uid", "gid", "mtime_ns", "inode", "device", "nlink")},
        "link_target": "", "server_status": "RESIDENT",
    } for m in members]
    index_row = {
        "experiment": experiment, "package": archive_name, "kind": receipt["stage"], "files": receipt["member_count"],
        "original_bytes": receipt["uncompressed_bytes"], "archive_bytes": receipt["archive_bytes"],
        "sha256": receipt["sha256"], "verified": True, "removed_files": 0, "resident_files": len(file_rows),
        "original_roots": receipt["server_base"] + "/" + receipt["stage"], "status": "VERIFIED_ARCHIVE_ONLY",
    }
    marker = output / "INDEX_UPDATE.json"
    if marker.exists():
        published = json.loads(marker.read_bytes())
        if published["archive"] != archive_name or published["sha256"] != receipt["sha256"]:
            raise ValueError("Existing index receipt names another archive")
        return published
    with index_lock(root):
        items = (
            (root / "files.csv", "archive", file_rows),
            (root / "index.csv", "package", [index_row]),
        )
        revisions = [(path, *revised_index(path, key, archive_name, rows)) for path, key, rows in items]
        for path, original, updated in revisions:
            replace_if_stable(path, original, updated)
        audit = {
            "status": "PUBLISHED", "archive": archive_name, "sha256": receipt["sha256"],
            "indexed_source_files": len(file_rows),
            "index_files": {path.name: {"before_sha256": digest(original), "after_sha256": digest(updated)}
                            for path, original, updated in revisions},
        }
        with marker.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(audit, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--verified-arm", type=Path, required=True)
    args = parser.parse_args()
    output = args.verified_arm
    final = json.loads((output / "VERIFIED.json").read_bytes())
    inventory_raw = (output / "REMOTE_INVENTORY.json").read_bytes()
    if digest(inventory_raw) != final["remote_inventory_sha256"]:
        raise ValueError("Archived inventory SHA256 differs from package receipt")
    with (output / final["archive"]).open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != final["sha256"]:
        raise ValueError("Archived binary SHA256 differs from package receipt")
    print(json.dumps(publish(args.index_root, output, final, json.loads(inventory_raw)["members"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
