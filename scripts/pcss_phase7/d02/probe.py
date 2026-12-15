"""Post-upstream frozen single-A readouts. Qualified D02 states are installed on the original B05 E000."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import time

from scripts.pcss_phase7.engine.native import check_lease
from scripts.pcss_phase7.stages.inputs import BASE
from tools.exp18.common import require, sha256, write_json_exclusive
from . import plan, recovery, transfer


def evidence(task, pin):
    root = BASE/task/"formal"
    proof = recovery.pinned(root/"DONE.json", pin)
    require(task in plan.TASKS and proof["status"] == "PASS_D02" and proof["task"] == task
            and proof["stage"] == "formal" and proof["population"] == plan.PIN
            and proof["effective_updates"] == proof["formal_updates"] == plan.N
            and proof["classes"] == plan.TOTAL and proof["rois"] == sum(plan.TOTAL)
            and proof["VAL"] == proof["TEST"] == 0 and not any(proof["guard"].values())
            and proof["normal_used"] == (0 if task == "D02AP" else 9844)
            and sha256(root/"steps.jsonl") == proof["steps"]
            and sha256(root/"prefix_final.pt") == proof["prefix"], "Expected a complete Q1 pretraining")
    return proof


def extract(out, tasks):
    from scripts.pcss_phase7.a01 import probe as a01
    import torch
    a01.configure()
    start = time.monotonic()
    trained = {k: evidence(k, pin) for k, pin in tasks.items()}
    require(len({p["population_actual"] for p in trained.values()}) == len({p["identity"] for p in trained.values()})
            == 1, "D02 exposure or initialization mismatch")
    spec = a01.read_manifest()
    info = a01.prepare(out)
    model, projection, prefix_pin = a01.model_and_projection()
    model.to(a01.kd.DEVICE)
    references, reports, installed = {}, {}, {}
    base = a01.frozen_hash(model)
    require(base == "37baeaa58fd3c533ecdf4475e9f70c2d9d12ff04629df0dfde181ce44fa7eda7",
            "Unexpected COCO initial model")
    reports["COCO"] = a01.evaluate("COCO", model, projection, info, out, references, base, a01.inputs.PROBE["nano"])
    path = "T02/E000.pt"
    data = spec["checkpoints"][path]
    for task in ["T02_E000", *trained]:
        check_lease()
        require(a01.load_master(model, data, path, prefix_pin) == a01.frozen_hash(model) == plan.INITIAL,
                "Original B05 E000")
        source = data["sha256"]
        if task != "T02_E000":
            source = trained[task]["prefix"]
            installed[task] = transfer.install(model, BASE/task/"formal/prefix_final.pt", source, task)
            require(installed[task] == trained[task]["transfer"], "Transferred parameter identity")
        reports[task] = a01.evaluate(task, model, projection, info, out, references, a01.frozen_hash(model), source)
    return dict(status="PASS_D02_READOUT", seed=42, updates=0, split="TRAIN", VAL=0, TEST=0, states=reports,
                completed=tasks, installed=installed, manifest=a01.PIN, layers=a01.LAYERS, teacher=a01.TEACHER,
                population=plan.PIN, actual=next(iter(trained.values()))["population_actual"],
                identity=next(iter(trained.values()))["identity"], inputs=a01.inputs.PROBE,
                seconds=time.monotonic()-start, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), bounds=info["bounds"], source=sha256(Path(__file__)),
                readout=sha256(Path(a01.__file__)), lease=os.environ["P7_TOKEN"])


def main():
    from tools.pcss_v04.pilot_run import set_scratch
    from scripts.pcss_phase6b.b02.isolation import train_io
    check_lease()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--a", help="D02AP formal DONE.json SHA")
    cli.add_argument("--n", help="D02NP formal DONE.json SHA")
    args = cli.parse_args()
    tasks = {k: pin for k, pin in zip(plan.TASKS, (args.a, args.n), strict=True) if pin}
    out = args.out.absolute()
    require(tasks and out.parent == BASE and out.resolve() == out and not out.exists()
            and re.fullmatch("d02_probe_[0-9]{2}", out.name), "New post-upstream probe only")
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir()
        os.chdir(set_scratch(out)/"tmp")
        guard = train_io(out)
        with guard.scope():
            result = extract(out, tasks)
            require(not any(guard.train.events.values()), "TRAIN-only readout")
            result["guard"] = guard.train.events
            proof = write_json_exclusive(out/"DONE.json", result)
        print("PASS_D02_READOUT", sorted(tasks), proof["sha256"], flush=True)


if __name__ == "__main__":
    main()
