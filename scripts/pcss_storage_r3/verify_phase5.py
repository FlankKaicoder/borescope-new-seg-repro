"""Offline verification of the Phase 5 package set before changing retention.

Adapts tools/pcss_phase3/archive_arm.py's exact member comparison. A gzip
reader must also reach EOF (CRC + ISIZE), even if tar ends earlier. Run against
the pre-R3 catalogue or a byte-identical snapshot of its two CSVs.
"""
import argparse
import csv
import gzip
import hashlib
import json
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

PREFIX = "exp18/pcss-phase5-yolo26-seed42-20261210/"
ANCHOR = ("exp18/pcss-phase4-storage-governance-20261210/authorized-cleanup/"
          "retention-status-transition-phase34/RETENTION_STATUS_UPDATE.json")
INDEXES = ("files.csv", "index.csv")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    stat = path.stat()
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def safe(name):
    path = PurePosixPath(name)
    require(name and not path.is_absolute() and ".." not in path.parts
            and str(path) == name and "\\" not in name and ":" not in name
            and "test" not in name.lower(), "Unexpected archive name")
    return name


def selected(path, key):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [r for r in csv.DictReader(file) if r[key].startswith(PREFIX)]


def inventory(path, expected):
    receipt = json.loads((path / "VERIFIED.json").read_bytes())
    source = path / "REMOTE_INVENTORY.json"
    require(receipt["status"] == "VERIFIED"
            and sha(source) == receipt["remote_inventory_sha256"]
            and sha(path / "REMOTE_SHA256SUMS") == receipt["remote_member_manifest_sha256"],
            path)
    members = json.loads(source.read_bytes())["members"]
    require(len(expected) == len(members) == receipt["member_count"]
            and set(expected) == {x["member"] for x in members}, path)
    for item in members:
        row = expected[item["member"]]
        require(all(str(value) == row[k] for k, value in item.items()), item["member"])
    for name, digest in receipt["run_control_sha256"].items():
        require(sha(path / "run-controls" / safe(name)) == digest, name)
    return receipt


def verify_members(raw, expected, chosen, sample):
    seen = set()
    with tarfile.open(fileobj=raw, mode="r|", bufsize=1024 * 1024) as archive:
        for member in archive:
            name = member.name
            require(member.isfile() and name in expected and name not in seen, name)
            row = expected[name]
            require(member.size == int(row["bytes"]), name)
            with archive.extractfile(member) as body:
                if name == chosen:
                    with sample.open("xb") as out:
                        while block := body.read(1024 * 1024):
                            out.write(block)
                    require(sample.stat().st_size == member.size, name)
                    digest = sha(sample)
                    with zipfile.ZipFile(sample) as weights:
                        require(weights.testzip() is None, name)
                else:
                    digest = hashlib.file_digest(body, "sha256").hexdigest()
            require(digest == row["sha256"], name)
            seen.add(name)
    require(seen == set(expected), "Unexpected member coverage")


def verify(root, out, entry, members):
    key = safe(entry["package"])
    path = root / key
    require(path.resolve(strict=True) == path and path.is_file(), key)
    info = identity(path)
    expected = {r["member"]: r for r in members}
    original = sum(int(r["bytes"]) for r in members)
    require(len(expected) == len(members) == int(entry["files"])
            and original == int(entry["original_bytes"])
            and info["bytes"] == int(entry["archive_bytes"])
            and sha(path) == entry["sha256"], key)
    direct = entry["kind"] == "source"
    sample_record = None
    training = entry["kind"] in ("smoke", "formal")
    if direct:
        require(list(expected) == [""] and original == info["bytes"]
                and expected[""]["sha256"] == entry["sha256"], key)
    else:
        for name in expected:
            safe(name)
    chosen = sample = None
    if training:
        receipt = inventory(path.parent, expected)
        checkpoints = sorted(k for k in expected if k.endswith(".pt"))
        require(receipt["sha256"] == entry["sha256"]
                and len(checkpoints) == receipt["checkpoint_pt_members"] > 0, key)
        chosen = checkpoints[-1]
        sample = out / "restore" / (path.parents[1].name + "-" + path.parent.name
                                    + "-" + PurePosixPath(chosen).name)
        sample_record = dict(member=chosen, file=sample.relative_to(out).as_posix(),
                             bytes=int(expected[chosen]["bytes"]), sha256=expected[chosen]["sha256"],
                             zip_crc=True)
    with gzip.open(path, "rb") as raw:
        if not direct:
            verify_members(raw, expected, chosen, sample)
        while raw.read(1024 * 1024):
            pass
    require(identity(path) == info, "Package changed during read")
    info.update(sha256=entry["sha256"], members=len(members), original_bytes=original,
                kind=entry["kind"], status="PASS", gzip_crc=True, restore=sample_record,
                checkpoint_count=len(checkpoints) if training else 0,
                mode="whole_source_file" if direct else "exact_tar_members")
    print("PASS", key, flush=True)
    return key, info


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run(root, catalogue, out):
    root = root.resolve(strict=True)
    hashes = {s: sha(catalogue / s) for s in INDEXES}
    entries = selected(catalogue / "index.csv", "package")
    files = selected(catalogue / "files.csv", "archive")
    groups = defaultdict(list)
    for item in files:
        require(item["server_status"] == "RESIDENT" and item["kind"] == "file"
                and item["server_path"].startswith("/root/p5")
                and "test" not in item["server_path"].lower(), "Unexpected source")
        groups[item["archive"]].append(item)
    require(len({r["server_path"] for r in files}) == len(files) == 15697
            and len(entries) == len(groups) == 43, "Incomplete catalogue")
    last = json.loads((root / ANCHOR).read_bytes())
    chain = {"files.csv": last["after_sha256"], "index.csv": last["package_index_sha256"]}
    for entry in entries:
        key = safe(entry["package"])
        receipt = json.loads(((root / key).parent / "INDEX_UPDATE.json").read_bytes())
        require(receipt["status"] == "PUBLISHED" and receipt["archive"] == key
                and receipt["sha256"] == entry["sha256"]
                and receipt["indexed_source_files"] == len(groups[key]), key)
        for index in INDEXES:
            node = receipt["index_files"][index]
            require(node["before_sha256"] == chain[index], "Broken chain at " + key)
            chain[index] = node["after_sha256"]
    require(chain == hashes, "Expected original pre-R3 indexes")
    out.mkdir(parents=True, exist_ok=False)
    (out / "restore").mkdir()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(verify, root, out, item, groups[item["package"]]) for item in entries]
        packages = dict(job.result() for job in jobs)
    require({s: sha(catalogue / s) for s in INDEXES} == hashes, "Indexes changed")
    result = dict(status="PASS", index_sha256=hashes, chain_links_per_index=len(entries),
                  packages=len(packages), members=len(files),
                  bytes=sum(r["bytes"] for r in packages.values()),
                  original_bytes=sum(r["original_bytes"] for r in packages.values()),
                  checkpoints=sum(r["checkpoint_count"] for r in packages.values()),
                  restored=sum(bool(r["restore"]) for r in packages.values()))
    require(result["restored"] == 16 and result["checkpoints"] == 240, result)
    write(out / "packages.json", packages)
    result["packages_sha256"] = sha(out / "packages.json")
    write(out / "summary.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalogue", type=Path)
    args = parser.parse_args()
    run(args.root, args.catalogue or args.root, args.output)
