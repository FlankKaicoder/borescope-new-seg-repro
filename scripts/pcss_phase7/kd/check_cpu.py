"""CPU-only metadata, geometry and recovery checks, with no teacher or student forward."""
import argparse
from pathlib import Path
import os

from tools.exp18.common import digest, require
from .diagnose import ROSTER, decide
from .roster import roster


def main():
    p = argparse.ArgumentParser()
    for k in ("inputs", "nano", "probe"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    from torch import nn
    from scripts.pcss_phase6b.b05 import probe_backbones as nets
    from . import student, teacher, prefix
    from .run import E000, ORDER

    torch.set_num_threads(2)
    require(not torch.cuda.is_initialized(), "CPU fixture only")
    rows = roster(args.probe.resolve())
    require(digest(rows) == ROSTER and sum(r["fg"]+r["bg"] for r in rows[:24]) == 5947, "Pinned roster")
    teacher.geometry_test()
    for size, n in teacher.VALID.items():
        full = teacher.valid_grid({"source_size": [640, 640]}, size)
        narrow = teacher.valid_grid({"source_size": [640, 320]}, size)
        require(int(full.sum()) == n*n and 0 < int(narrow.sum()) < n*n, "Physical support")
        require(student.tensor_hash(full) == student.tree_hash(full), "Cache hash changed")
    groups = [dict(**r, canvas560=.1, canvas1120=.12, derived1120=.9) for r in rows]
    report = {k: dict(valid=True, free_after=5*2**30, estimated_668_seconds=100, target_bytes=6*2**30)
              for k in ("canvas560", "canvas1120", "derived1120")}
    require(decide(report, groups, 24*2**30)["selected"] == 1120, "Positive fixture")
    require(decide(report, groups, 8*2**30)["selected"] == 560, "Insufficient memory")
    groups[-1]["canvas1120"] = .01
    require(decide(report, groups, 24*2**30)["selected"] == 560, "One unsupported class")
    source = nets.verified(args.inputs.resolve(), "dinov2")
    frozen = teacher.Teacher(source)
    require(len(dict(frozen.named_buffers())) == 177 and not list(frozen.parameters()), "Teacher not frozen")
    model, _ = student.load_checkpoint(str(nets.verified(args.nano.resolve(), "nano")), device="cpu")
    student.inspect(nn.Sequential(*list(model.model.children())[:17]))
    require(student.tree_hash(prefix.state(model)) == E000 and len(prefix.state(model)) == 348, "Source hash")
    require(student.tree_hash(student.old.sample_order()) == ORDER, "TRAIN order")
    require(not torch.cuda.is_initialized(), "Unexpected CUDA")
    print("PASS B03P frozen inputs, ancestry, geometry, sample order and decision fixtures")


if __name__ == "__main__":
    main()
