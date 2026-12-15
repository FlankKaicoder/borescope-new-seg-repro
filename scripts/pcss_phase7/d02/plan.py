"""Freeze the first 2,000 nonempty TRAIN Q1 steps. Never sample replacement ROIs."""

import argparse
import json
from pathlib import Path

from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
from scripts.pcss_phase7.a03 import identity
from scripts.pcss_phase7.stages.inputs import REPLAY
from tools.exp18.common import digest, require, sha256, write_json_exclusive

N = 2000
SEED = 42
CLASSES = (0, 1, 2, 3, 4, 6)
PIN = "9dd21c8299d52d3fb74183e3c049d6a41b2a0d65d43ac96542942103ae0ad2c2"
TOTAL = [848, 1563, 2259, 2477, 959, 2630]
INITIAL = "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
WEIGHTS = "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe"
TASKS = ("D02AP", "D02NP")
L1 = (4, 21, 355, 2129)
IDENTITY_FIELDS = ("step", "keep", "keys", "targets", "plan")


def compact(item):
    return {k: item[k] for k in IDENTITY_FIELDS}


def verify(steps, qualified):
    keys = [k for item in steps for k in item["keys"]]
    require(len(steps) == N and steps[-1]["step"] == 2174 and digest(steps) == PIN
            and all(qualified[k]["Q1"] for k in keys)
            and set(keys) == {k for k in qualified if qualified[k]["Q1"]},
            "Incomplete or modified Q1 stream")
    counts = [sum(qualified[k]["cls"] == cls for k in keys) for cls in CLASSES]
    require(counts == TOTAL and len(keys) == 10736, "Unexpected exposure")
    sources = {qualified[k]["source"] for k in keys}
    groups = {qualified[k]["group"] for k in keys}
    require(len(sources) == 320 and len(groups) == 304 and len(set(keys)) == 470, "Q1 population")
    stress = []
    for item in steps:
        if item["step"] in L1:
            stress.append(dict(step=item["step"], rois=len(item["keys"]),
                               sources=len({qualified[k]["source"] for k in item["keys"]})))
    return dict(seed=SEED, grade="Q1", schedule=PIN, count=N, last_source=2174, classes=counts, rois=len(keys),
                sources=len(sources), groups=len(groups), polygons=len(set(keys)), qualifying_stress=stress,
                skipped=2174-N, first=[r["step"] for r in steps[:3]], native=REPLAY[42][0],
                overlay=REPLAY[42][1], qualification=identity.PIN)


def schedule(qualification):
    steps = []
    for source in range(1, 2175):
        selection = compact(qualification.selection(source, "Q1"))
        if selection["keys"]:
            steps.append(selection)
    return steps, verify(steps, qualification.rows)


def independent(plan, qual):
    require(plan.resolve(strict=True) == plan and qual.resolve(strict=True) == qual
            and sha256(qual) == identity.PIN, "Expected private A03 receipt")
    qualified = identity.validate(json.loads(qual.read_bytes()))
    steps = []
    for epoch in range(200):
        for item in read_plan_epoch(plan, REPLAY[42][1], epoch):
            ids = [i for i, k in enumerate(item["selected"]) if qualified[k]["Q1"]]
            if ids:
                steps.append(dict(step=item["step"], keep=ids, keys=[item["selected"][i] for i in ids],
                                  targets=[item["target_sha256"][i] for i in ids], plan=digest(item)))
    require(len(steps) == 3882, "Eligible step count")
    return steps[:N], len(steps), qualified


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "qual", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    steps, total, qualified = independent(args.plan.absolute(), args.qual.absolute())
    record = verify(steps, qualified)
    require(record["first"] == [4, 5, 6] and max(len(r["keys"]) for r in steps) == 21
            and max(len({qualified[k]["source"] for k in item["keys"]}) for item in steps) == 15,
            "Invalid L1 selection")
    proof = dict(status="PASS_Q1_SCHEDULE", eligible=total, inputs=4200, metadata=record, formal_updates=0,
                 diagnosis="No model, no image, no user relabeling", initial=INITIAL, weights=WEIGHTS)
    out = args.out.absolute()
    require(not out.exists() and out.resolve() == out and not out.is_relative_to(args.plan.resolve()),
            "Fresh output")
    print("PASS", write_json_exclusive(out, proof)["sha256"])


if __name__ == "__main__":
    main()
