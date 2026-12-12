"""Recover only the historical Exp02.2 VAL group/size evidence, cross-checked against Phase 1."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import tarfile

VAL_HASH = "f4306d300b5efaafd58d05effe7cc9ce2b3f27cb73d02ad663f274bede9b7162"
AUDIT_HASH = "3e69096ebfbd1383621480037d1ce2ed059d5db801525e5b9465f1ce8292abf1"
MEMBER = ("root/autodl-tmp/borescope-new-seg-repro/results/evaluation/"
          "exp02_2_size_error_audit_20260812T141548Z/size_error_audit/gt_instance_audit.csv")


def table(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Historical input SHA256 mismatch")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True, help="Exp00–12 results/evaluation archive directory")
    parser.add_argument("--roi", type=Path, required=True, help="Phase 1 probe-01/results directory")
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    if args.private.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Write private evidence outside the repository")
    frozen = table((args.roi / "val_roi_coverage.csv").read_bytes(), VAL_HASH)
    with tarfile.open(args.evaluation / "core.tar.gz", "r|gz") as archive:
        member = next(x for x in archive if x.name == MEMBER)
        if not member.isfile() or member.size != 36525:
            raise ValueError("Unexpected Exp02.2 VAL evidence member")
        data = archive.extractfile(member).read()
    rows = table(data, AUDIT_HASH)
    expected = sorted((x["image_id"], x["polygon_ordinal"], x["class_id"]) for x in frozen)
    actual = sorted((x["stem"], x["gt_index"], x["class_id"]) for x in rows)
    if actual != expected or len(rows) != 296 or len({x["stem"] for x in rows}) != 154:
        raise ValueError("Exp02.2 and Phase 1 VAL target identities differ")
    groups = {x["near_duplicate_group_id"] or "singleton_" + x["stem"] for x in rows}
    args.private.mkdir(exist_ok=True, parents=True)
    with (args.private / "val_gt_instance_audit.csv").open("xb") as stream:
        stream.write(data)
    print(f"Exp02.2 VAL-only member SHA256 {AUDIT_HASH} verified.")
    print(f"Phase 1 VAL SHA256 {VAL_HASH} verified.")
    print(f"Image ID, ordinal and class agree for 154 images, 296 instances and {len(groups)} visual groups.")


if __name__ == "__main__":
    main()
