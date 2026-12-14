"""Verify the Windows archive bytes for each row of the authorized cleanup plan."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile


PINNED_SHA256 = "024981fba988860c8dd93539062560380273f84c4ab499da1847b40e4f5de32e"
PINNED_ROWS = 277
ARCHIVE_ROOT = Path(os.environ["R3_JOB"]).parents[1]
WHOLE_FILE = {"", "(whole file)"}
SHA256 = re.compile(r"[0-9a-f]{64}")
CST = timezone(timedelta(hours=8))
BLOCK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(CST).isoformat(timespec="seconds")


def sha_stream(stream):
    h = hashlib.sha256()
    count = 0
    for value in iter(lambda: stream.read(BLOCK), b""):
        h.update(value)
        count += len(value)
    return h.hexdigest(), count


def stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def read_plan(path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(digest == PINNED_SHA256, "Cleanup plan SHA256 differs from the authorized CSV")
    rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
    require(len(rows) == PINNED_ROWS and len({row["server_path"] for row in rows}) == PINNED_ROWS,
            "Expected 277 unique authorized server paths")
    for row in rows:
        candidate = PurePosixPath(row["server_path"])
        require(candidate.is_absolute() and ".." not in candidate.parts
                and candidate.as_posix() == row["server_path"], "Noncanonical authorized server path")
        require(SHA256.fullmatch(row["sha256"]) is not None and SHA256.fullmatch(row["archive_sha256"]) is not None
                and int(row["bytes"]) >= 0 and row["archive_verified"] == "PATH_SIZE_SHA256_VERIFIED",
                f"Invalid candidate hash, size or previous evidence: {candidate}")
    return digest, rows


def member_key(name):
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in name,
            f"Invalid archival member path: {name}")
    return relative.as_posix()


def members_in_tar(handle, requested):
    result, counts = {}, Counter()
    with tarfile.open(fileobj=handle, mode="r|*", bufsize=BLOCK) as archive:
        for info in archive:
            name = member_key(info.name)
            if name not in requested:
                continue
            counts[name] += 1
            if counts[name] != 1:
                result[name] = {"error": "Duplicate matching tar member"}
                continue
            if not info.isreg():
                result[name] = {"error": "Matching member is not a regular file"}
                continue
            member = archive.extractfile(info)
            if member is None:
                result[name] = {"error": "Matching member is unreadable"}
                continue
            with member:
                digest, size = sha_stream(member)
            result[name] = {"sha256": digest, "bytes": size, "header_bytes": info.size}
    return result


def item_receipt(row, archive_stamp):
    return {"status": "HOLD", "bytes": int(row["bytes"]), "sha256": row["sha256"], "archive": row["archive"],
            "archive_sha256": row["archive_sha256"], "member": row["member"], "stamp": archive_stamp,
            "verification": "whole_file_sha256" if row["member"] in WHOLE_FILE else "tar_member_sha256_and_size"}


def verify_package(path_string, rows):
    path = Path(path_string)
    declared = {row["archive_sha256"] for row in rows}
    package = {"archive": path_string, "sha256": None, "bytes": None, "stamp": None,
               "requested_rows": len(rows), "verified_rows": 0, "status": "HOLD"}
    result = {row["server_path"]: item_receipt(row, None) for row in rows}
    member_map = {}
    archive_error = None
    try:
        require(len(declared) == 1, "Conflicting expected SHA256 on one archival pathname")
        package["expected_sha256"], = declared
        absolute = path.resolve(strict=True)
        require(absolute == path and absolute.is_relative_to(ARCHIVE_ROOT.resolve(strict=True)) and not path.is_symlink(),
                "Archive resolved outside the exact Windows path under the archive root")
        expected = path.stat()
        require(stat.S_ISREG(expected.st_mode), "Archive is not a regular file")
        package["stamp"] = stamp(expected)
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            # Windows Path.stat() and fstat() use different ctime semantics.
            # Check each via its own API and join their shared identity fields.
            fd_stamp = stamp(before)
            require(fd_stamp[:4] == package["stamp"][:4], "Archive identity changed while being opened")
            package["sha256"], streamed_size = sha_stream(handle)
            package["bytes"] = streamed_size
            require(streamed_size == before.st_size and package["sha256"] == package["expected_sha256"],
                    "Fresh whole-archive SHA256 or size verification failed")
            named_members = {member_key(row["member"]) for row in rows if row["member"] not in WHOLE_FILE}
            package["requested_unique_members"] = len(named_members)
            if named_members:
                handle.seek(0)
                try:
                    member_map = members_in_tar(handle, named_members)
                except (tarfile.TarError, OSError, ValueError) as error:
                    archive_error = f"{type(error).__name__}: {error}"
            after = os.fstat(handle.fileno())
            require(stamp(after) == fd_stamp and package["stamp"] == stamp(path.stat()),
                    "Archive metadata changed during or between package and member reads")
        for row in rows:
            item = result[row["server_path"]]
            item["stamp"] = package["stamp"]
            if row["member"] in WHOLE_FILE:
                observed = {"sha256": package["sha256"], "bytes": package["bytes"], "header_bytes": package["bytes"]}
            elif archive_error:
                observed = {"error": archive_error}
            else:
                observed = member_map.get(member_key(row["member"]), {"error": "Requested member is absent"})
            if "error" in observed:
                item["error"] = observed["error"]
                continue
            item.update(observed_bytes=observed["bytes"], observed_sha256=observed["sha256"])
            if observed["bytes"] != observed["header_bytes"] or observed["bytes"] != item["bytes"] or observed["sha256"] != item["sha256"]:
                item["error"] = "Requested source bytes or SHA256 differ from the fresh archive read"
                continue
            item["status"] = "PASS"
    except (OSError, ValueError) as error:
        package["error"] = f"{type(error).__name__}: {error}"
        for item in result.values():
            item.update(status="HOLD", error=package["error"], stamp=package["stamp"])
    package["verified_rows"] = sum(item["status"] == "PASS" for item in result.values())
    package["status"] = "PASS" if package["verified_rows"] == len(rows) else "HOLD"
    return package, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = now()
    require(not args.output.exists(), "Existing preflight evidence remains preserved")
    digest, rows = read_plan(args.csv)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["archive"]].append(row)
    packages, items = [], {}
    for name, subset in sorted(grouped.items()):
        relative_archive = PurePosixPath(name)
        require(not relative_archive.is_absolute() and ".." not in relative_archive.parts
                and "\\" not in name and relative_archive.as_posix() == name,
                "Noncanonical relative Windows archive path in the authorized CSV")
        archive_path = (ARCHIVE_ROOT / relative_archive).as_posix()
        package, by_path = verify_package(archive_path, subset)
        package.update(archive=name, archive_path=archive_path)
        for item in by_path.values():
            item["archive_path"] = archive_path
        packages.append(package)
        items.update(by_path)
        print(f"{package['status']} {package['verified_rows']}/{len(subset)} {name}", flush=True)
    verified = sum(row["status"] == "PASS" for row in items.values())
    result = {
        "schema": "AUTHORIZED_CLEANUP_LOCAL_ARCHIVE_PREFLIGHT_V1",
        "status": "PASS" if verified == PINNED_ROWS else "HOLD",
        "csv": args.csv.resolve().as_posix(), "csv_sha256": digest,
        "row_count": len(rows), "verified_count": verified, "archive_package_count": len(packages),
        "started_at_cst": started, "finished_at_cst": now(), "archive_writes": 0, "server_accesses": 0,
        "stamp_fields": ["st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"],
        "item_by_path": items, "packages": packages,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(f"{result['status']} rows={len(rows)} verified={verified} packages={len(packages)}", flush=True)
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
