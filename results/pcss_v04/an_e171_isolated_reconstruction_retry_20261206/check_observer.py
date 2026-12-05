"""Tiny CPU checks for this forensic observer, with no experimental inputs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision import ops

from forensic_observer import observe_once
from tools.exp15.regions import supervised_contrast


root = Path(sys.argv[1])
model = torch.nn.Module()
model.model = torch.nn.ModuleList([torch.nn.Identity()])
classes = np.array([1, 1, 2, 2])
same_class = classes[:, None] == classes[None, :]
positive = same_class & ~np.eye(4, dtype=bool)
negative = ~same_class
regions = SimpleNamespace(cells=np.ones(4), pairs=lambda: (positive, negative, np.ones(4, dtype=bool)))
embedding = torch.tensor([[1.0, 0], [0.75, 0.25], [0, 1.0], [0.25, 0.75]])
feature = torch.ones(1, 1, 8, 8)
boxes = torch.tensor([[0.0, 0.0, 0.0, 8.0, 8.0]])


def forward():
    return {
        "loss": supervised_contrast(model.model[0](embedding), classes, regions),
        "roi": ops.roi_align(feature, boxes, (2, 2), aligned=True),
    }


reference = forward()
observed = {}
result = observe_once(model, lambda: observed.update(forward()) or observed, {"embedding": embedding}, root / "finite")
assert result["status"] == "FORWARD_RETURNED_FINITE"
assert all(torch.equal(reference[name], observed[name]) for name in reference)
events = [json.loads(line)["event"] for line in (root / "finite" / "observer_events.jsonl").read_text().splitlines()]
assert events.count("legitimate_supcon_mask_sentinel") == 1
assert events.count("opaque_compiled_roi_output") == 1

sample = torch.tensor([65504.0, 1.0], dtype=torch.float16)
unreached = []


def overflow():
    _ = torch.empty_like(sample)
    result = sample * 2.0
    unreached.append(True)
    return result


result = observe_once(model, overflow, {"sample": sample}, root / "overflow")
assert not unreached and result["status"] == "STOPPED_AT_FIRST_OBSERVED_NONFINITE"
first = result["first_nonfinite"]
assert first["operator"] == "aten.mul.Tensor"
assert first["outputs"][0]["positive_inf_count"] == 1
assert first["outputs"][0]["finite_min"] == first["outputs"][0]["finite_max"] == 2
assert not torch.cuda.is_initialized()
print(json.dumps({"status": "PASS_OBSERVER_SYNTHETIC_CPU", "finite_values_unchanged": True,
                  "supcon_mask_sentinel_verified": True, "original_roi_call_boundary": True,
                  "first_overflow_and_early_stop_verified": first, "cuda_initialized": False}, indent=2))
