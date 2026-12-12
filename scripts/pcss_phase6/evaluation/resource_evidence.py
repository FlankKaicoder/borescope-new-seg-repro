"""Audit Phase 5 replay cost proxies and historical paper receipts, without running VAL."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile


def check(condition):
    if not condition:
        raise ValueError("Historical replay evidence differs")


def audited_member(base, suffix):
    manifest = (base / "REMOTE_SHA256SUMS").read_bytes()
    sha = hashlib.sha256(manifest).hexdigest()
    verified = json.loads((base / "VERIFIED.json").read_bytes())
    check(verified["status"] == "VERIFIED" and sha == verified["remote_member_manifest_sha256"])
    matched = [r.split("  ", 1) for r in manifest.decode().splitlines() if r.endswith(suffix)]
    check(len(matched) == 1)
    expected, path = matched[0]
    with tarfile.open(base / "evidence.tar.gz", "r:gz") as tar:
        member = tar.getmember(path)
        check(member.isfile() and member.size < 65536)
        raw = tar.extractfile(member).read()
        check(hashlib.sha256(raw).hexdigest() == expected)
    return json.loads(raw), expected


def evidence(root, out):
    with (out/"replay_plan.csv").open(encoding="utf-8", newline="") as stream:
        arms = list(csv.DictReader(stream))
    stats = []
    for r in arms:
        arm = r["arm"]
        base = root / ("formal-"+arm)
        raw = (base/"REMOTE_INVENTORY.json").read_bytes()
        inv_sha = hashlib.sha256(raw).hexdigest()
        check(inv_sha == json.loads((base/"VERIFIED.json").read_bytes())["remote_inventory_sha256"])
        files = {m["member"]:m for m in json.loads(raw)["members"]}
        checkpoint = files[f"{arm}/checkpoints/E{r['epoch']}.pt"]
        check(checkpoint["sha256"] == r["checkpoint_sha256"])
        def time_ns(action, epoch):
            return files[f"{arm}/val/{action}_{epoch:03d}_MASTER_STANDARD.json"]["mtime_ns"]
        times = [(time_ns("validation", e) - time_ns("begin", e))/1e9 for e in range(5,201,5)]
        check(min(times) > 0)
        stats.append(dict(arm=arm, n=len(times), checkpoint_bytes=checkpoint["bytes"],
                          min_s=min(times), median_s=median(times), max_s=max(times), inventory_sha256=inv_sha))
    hold, cpu_hash = audited_member(root/"paper-val-cpu-hold-provenance", "PAPER_VAL_HOLD.json")
    passed, cuda_hash = audited_member(root/"p5paper_y26_seed42_20261210_selected_cuda", "PAPER_VAL.json")
    pcss, = [a for a in arms if a["arm"] == "pcss"]
    check(hold["status"] == "HOLD" and passed["status"] == "PASS"
          and hold["source_checkpoint_sha256"] == passed["checkpoint_sha256"] == pcss["checkpoint_sha256"]
          and hold["formal_sha256"] == passed["evaluation_sha256"] == pcss["evaluation_sha256"])
    return dict(history=stats, method="MASTER_STANDARD validation mtime minus begin mtime",
                cpu_hold_receipt=cpu_hash, cuda_pass_receipt=cuda_hash, cpu_differences=hold["comparison_fields"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase5_run03", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summary = json.dumps(evidence(args.phase5_run03,args.out), sort_keys=True, indent=2)
    print(summary)
    with (args.out/"resource_evidence.json").open("x",encoding="utf-8") as stream:
        stream.write(summary+"\n")
