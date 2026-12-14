"""Read two exact TRAIN members per R3 arm and stage. Compare the accepted Smoke prefix with formal."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from tools.exp18.common import digest, require, write_json_exclusive

PINS = {
    ("j0","smoke"): ("0883621c74c8f895cd9f8710f9ff414ea483669405f97bf12d77179464cef1e1",
                     "6beb74e64ee6bf903e2853dd2aaff90620b204f88ab953d1fef6c2454aa664d3"),
    ("j0","formal"): ("74ff1059678e5584b24f3a52c6af4bc638d0083ae50255ea3edb66bbe6a1061c",
                      "946d677342fbf028654c32982c7101e8fd9375a6cd5a7b5995cb2e499ec83962"),
    ("j1","smoke"): ("c87dc9fcd3675a6a420ec10b6ad83cbda0f03638567bd8b5061175f211ec881a",
                     "8b9857ac2543641333d8295f83e3def95f2e840bc4e7166799f67d0ef8c3f2b4"),
    ("j1","formal"): ("72167d162b9480eb6b40226506f2c642f9252c91cd3c2fa7fe0bb8d2a137f48f",
                      "555478f6400eae62ee11f26dcdf5bb7aedec70d57378c052f3bc21df5b5ecddb"),
    ("pcss","smoke"): ("b0f592f246c0ead037d7ea1641517a24ba5baa961b1ee4861505873176ff7e03",
                       "cd3b7cb0649d30a9b34907aece48b32228b1185cbe852d314ac5db41f9d60f0b"),
    ("pcss","formal"): ("4afa32df6d5c5e2a8beb40b8a17a488c75dec225557c661e09fad9896a5fe00b",
                        "61c9b730b917ef14e6141eb12ec31a93e650b261240b4783733d3e29bd7e7b2b"),
}
EXCLUDE = ("seconds","peak_allocated_bytes","peak_reserved_bytes","inactive_decoder_bitwise_unchanged")


def read(root, arm, phase):
    path = root / "pcss-phase5-yolo26-seed42-20261210/run-03" / f"{phase}-{arm}" / "evidence.tar.gz"
    require(path.resolve(strict=True) == path and path.is_file(), "Unbound evidence")
    names = [arm+"/checkpoints/E005.receipt.json", arm+"/steps.jsonl"]
    pins = dict(zip(names,PINS[arm,phase],strict=True))
    files = {}
    with tarfile.open(path, "r|gz", bufsize=2**20) as archive:
        for member in archive:
            if member.name not in pins:
                continue
            require(member.isfile() and member.name not in files, "Repeated or invalid TRAIN member")
            raw = archive.extractfile(member).read()
            require(sha256(raw).hexdigest()==pins[member.name], "Unbound TRAIN bytes")
            files[member.name] = raw
            if len(files)==2:
                break
    checkpoint = json.loads(files[names[0]])
    steps = files[names[1]].splitlines()
    require(checkpoint["epoch"]==5 and checkpoint["step"]==105 and len(steps)==(105 if phase=="smoke" else 4200),
            "Stage scope")
    records = [json.loads(r) for r in steps[:105]]
    require([r["step"] for r in records]==list(range(1,106)), "Noncontiguous prefix")
    return checkpoint["role_state_sha256"], [{k:v for k,v in r.items() if k not in EXCLUDE} for r in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp18", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    for arm in ("j0","j1","pcss"):
        roles, records = read(args.exp18.absolute(),arm,"smoke")
        after, paired = read(args.exp18.absolute(),arm,"formal")
        require(roles==after and set(roles)=={"MASTER","EMA"} and digest(records)==digest(paired),
                "Historical smoke/formal mismatch")
        report[arm] = dict(steps=len(records), common_prefix_sha256=digest(records), role_state_sha256=roles)
        print("PASS",arm,digest(records),flush=True)
    if args.out:
        write_json_exclusive(args.out,dict(seed=42, recipe="A0", historical_only=True, excluded=EXCLUDE, arms=report))


if __name__=="__main__":
    main()
