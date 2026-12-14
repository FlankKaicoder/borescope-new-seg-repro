"""Recheck exact Windows archive package SHA256 and stamps after the cleanup."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

from VERIFY_LOCAL_ARCHIVES import ARCHIVE_ROOT, PINNED_SHA256, now, read_plan, require, sha_stream, stamp


def verify_package(record):
    declared_path = Path(record["archive_path"])
    expected = ARCHIVE_ROOT / record["archive"]
    result = {"archive": record["archive"], "archive_path": declared_path.as_posix(),
              "status": "HOLD", "expected_sha256": record["expected_sha256"]}
    try:
        require(declared_path == expected and declared_path.resolve(strict=True) == declared_path,
                "Windows archive path differs")
        at_start = stamp(declared_path.stat())
        with declared_path.open("rb") as handle:
            opened = stamp(os.fstat(handle.fileno()))
            require(opened[:4] == at_start[:4], "Archive identity changed while opening")
            value, size = sha_stream(handle)
            closed = stamp(os.fstat(handle.fileno()))
        at_end = stamp(declared_path.stat())
        result.update(sha256=value, bytes=size, stamp=at_end,
                      hash_matches=value == record["expected_sha256"],
                      unchanged_within_check=at_start == at_end and opened == closed,
                      preflight_stamp_equal=record["stamp"] == at_end)
        require(result["hash_matches"] and result["unchanged_within_check"] and result["preflight_stamp_equal"]
                and size == record["bytes"] == at_end[2], "Archive SHA256, byte size, or file stamp changed")
        result["status"] = "PASS"
    except (OSError, ValueError) as error:
        result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = now()
    require(not args.output.exists(), "Existing post-cleanup evidence remains preserved")
    digest, rows = read_plan(args.csv)
    raw = args.preflight.read_bytes()
    preflight_sha = hashlib.sha256(raw).hexdigest()
    require(digest == PINNED_SHA256 and preflight_sha == args.preflight_sha256,
            "Whitelisted CSV or preflight seal differs")
    preflight = json.loads(raw)
    require(preflight["status"] == "PASS" and preflight["csv_sha256"] == digest,
            "Archive preflight did not pass this whitelist")
    expected = {row["archive"]: row["archive_sha256"] for row in rows}
    packages = preflight["packages"]
    require(len(packages) == len(expected) and
            {row["archive"]: row["sha256"] for row in packages} == expected,
            "Prior package scope differs from the whitelist")
    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = list(pool.map(verify_package, packages))
    failed = [row for row in checked if row["status"] != "PASS"]
    result = {"schema":"AUTHORIZED_CLEANUP_LOCAL_ARCHIVES_AFTER_V1","status":"HOLD" if failed else "PASS",
              "manifest_sha256":digest,"preflight_sha256":preflight_sha,"files_checked":len(checked),
              "affected_unique_packages":len(packages),"started_at_cst":started,"finished_at_cst":now(),
              "failures":failed,"files":checked,"server_accesses":0,"archive_writes":0}
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, sort_keys=True, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    print(f"{len(checked)} local archives rechecked; {len(failed)} differences", flush=True)
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
