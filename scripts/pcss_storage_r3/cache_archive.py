"""Check only indexed Phase 2-5 isolated TRAIN epoch-cache packages, offline.

Phase 5 uses the identity-pinned verification from this maintenance window.
The original roots disambiguate historical checkpoint-copy references.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

from verify_phase5 import PREFIX, identity, require, safe, sha, write

CACHE = re.compile(r"(?:j[01]|c[0-4]|pcss)/epoch_cache/\d{6}_[a-f0-9]{32}/"
                   r"dataset/labels_[a-f0-9]{32}\.cache")
PHASE = re.compile(r"exp18/pcss-phase[2-5]-")
ROOT = re.compile(r"/root/p[2-5]h200_[a-z0-9_]+/(?:formal|smoke)")


def audit(root, out, entry, rows, previous):
    key = safe(entry["package"])
    path = root / key
    require(path.is_file() and path.resolve(strict=True) == path, key)
    stamp = identity(path)
    base = entry["original_roots"]
    require(ROOT.fullmatch(base) and entry["verified"] == "True", key)
    direct = [r for r in rows if r["server_path"] == base + "/" + r["member"]]
    members = {safe(r["member"]): r for r in direct}
    caches = [k for k in members if CACHE.fullmatch(k)]
    require(caches and len(members) == len(direct) == int(entry["files"]), key)
    require(all(r["kind"] == "file" for r in direct), key)
    receipt = json.loads((path.parent / "VERIFIED.json").read_bytes())
    manifest = path.parent / "REMOTE_SHA256SUMS"
    require(receipt["status"] == "VERIFIED" and receipt["archive"] == path.name
            and receipt["member_count"] == len(members)
            and receipt["sha256"] == entry["sha256"]
            and receipt["archive_bytes"] == int(entry["archive_bytes"]) == stamp["bytes"]
            and receipt["uncompressed_bytes"] == int(entry["original_bytes"])
            == sum(int(r["bytes"]) for r in direct)
            and sha(manifest) == receipt["remote_member_manifest_sha256"], key)
    lines = manifest.read_text(encoding="utf-8").splitlines()
    require(len(lines) == len(members) and set(lines) == {
        f"{r['sha256']}  {r['member']}" for r in direct}, key)
    for r in rows:
        require(all(r[f] == members[r["member"]][f] for f in ("sha256", "bytes")), key)
    if key.startswith(PREFIX):
        prior = previous[key]
        require(prior["status"] == "PASS" and prior["gzip_crc"] and prior["restore"]
                and prior["sha256"] == entry["sha256"] and prior["members"] == len(members)
                and all(prior[k] == v for k, v in stamp.items()), key)
        mode = "verified_phase5_identity_match"
        restore = prior["restore"]
    else:
        mode = "fresh_stream"
        require(sha(path) == entry["sha256"], key)
        seen = set()
        chosen = sorted(caches)[0]
        sample = out / "restore" / (hashlib.sha256(key.encode()).hexdigest() + ".bin")
        with gzip.open(path, "rb") as data:
            with tarfile.open(fileobj=data, mode="r|", bufsize=1024*1024) as archive:
                for item in archive:
                    name = item.name
                    if item.isdir():
                        # Legacy Phase 2 tar includes directory metadata.
                        require(key.startswith("exp18/pcss-phase2-")
                                and safe(name).split("/")[0] == receipt["arm"]
                                and item.size == 0, name)
                        continue
                    require(item.isfile() and name in members and name not in seen, name)
                    row = members[name]
                    require(item.size == int(row["bytes"]), name)
                    with archive.extractfile(item) as body:
                        if name == chosen:
                            with sample.open("xb") as f:
                                shutil.copyfileobj(body, f)
                            require(sample.stat().st_size == item.size, name)
                            digest = sha(sample)
                        else:
                            digest = hashlib.file_digest(body, "sha256").hexdigest()
                    require(digest == row["sha256"], name)
                    seen.add(name)
            while data.read(1024*1024):
                pass
        require(seen == set(members), key)
        restore = dict(file=sample.relative_to(out).as_posix(), member=chosen,
                       sha256=members[chosen]["sha256"], bytes=sample.stat().st_size)
    require(identity(path) == stamp, key)
    stamp.update(status="PASS", members=len(members), sha256=entry["sha256"],
                 gzip_crc=True, restore=restore, mode=mode, cache_members=len(caches),
                 original_bytes=int(entry["original_bytes"]), aliases=len(rows)-len(members))
    print("PASS", key, len(caches), flush=True)
    return stamp


def run(root, out, catalogue, prior):
    info = json.loads((prior / "summary.json").read_bytes())
    require(info["status"] == "PASS" and
            sha(prior / "packages.json") == info["packages_sha256"], "Phase 5 receipt")
    previous = json.loads((prior / "packages.json").read_bytes())
    index_hash = {p: sha(catalogue / p) for p in ("files.csv", "index.csv")}
    with (catalogue / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        packages = {r["package"]: r for r in csv.DictReader(f) if PHASE.match(r["package"])}
    groups = defaultdict(list)
    keys = set()
    with (catalogue / "files.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["archive"] in packages:
                groups[r["archive"]].append(r)
                if CACHE.fullmatch(r["member"]):
                    keys.add(r["archive"])
    require(index_hash == {p: sha(catalogue / p) for p in index_hash}, "Catalogue changed")
    require(len(keys) == 37, "Unexpected run roster")
    out.mkdir(exist_ok=False)
    (out / "restore").mkdir()
    passed, held = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {k: pool.submit(audit, root, out, packages[k], groups[k], previous)
                for k in sorted(keys, key=lambda k: -int(packages[k]["archive_bytes"]))}
        for k, job in jobs.items():
            try:
                passed[k] = job.result()
            except Exception as exc:
                held[k] = repr(exc)
                print("HOLD", k, repr(exc), flush=True)
    write(out / "packages.json", passed)
    write(out / "held.json", held)
    summary = dict(status="PASS" if not held else "HOLD", index_sha256=index_hash,
                   packages=len(passed), held=len(held),
                   fresh=sum(v["mode"] == "fresh_stream" for v in passed.values()),
                   members=sum(v["members"] for v in passed.values()),
                   bytes=sum(v["bytes"] for v in passed.values()),
                   cache_members=sum(v["cache_members"] for v in passed.values()),
                   packages_sha256=sha(out / "packages.json"))
    write(out / "summary.json", summary)
    print(summary)
    if held:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalogue", type=Path)
    parser.add_argument("--verified", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve(), args.catalogue or args.root, args.verified)
