"""Compare the fused seven-class YOLO11 and YOLO26 prediction graphs on CPU."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from tools.exp18.common import require, sha256
from .eval import DENSE, END_TO_END, select_prediction_view


BASELINE_CHECKPOINT = "61de79e186e9eb310a05df5d1e76f05223c268462e9e28bef23db2b2d9fea5b4"
BASELINE_MASTER = "c1d628da3c0ba83e78038f93637e9a12a23c4aa7383bf6ca72e6cccdc0c3e925"


def measure(baseline, arm_root):
    import torch
    import ultralytics
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.torch_utils import get_flops
    from tools.exp18.checkpoint import state_hash
    from tools.pcss_v04.pilot_report import receipt_path

    require(ultralytics.__version__ == "8.4.117", "Use the pinned Phase 5 complexity estimator")
    torch.set_num_threads(2)
    start = json.loads((arm_root / "START.json").read_bytes())
    initial = start["e0_checkpoint"]
    require(start["arm"] == "j0" and initial["epoch"] == 0 and start["from_fresh_coco"] is True,
            "YOLO26 topology reference must be the sealed native E000")
    inputs = (
        ("yolo11", baseline, BASELINE_CHECKPOINT, BASELINE_MASTER, (DENSE,)),
        ("yolo26", receipt_path(arm_root, initial), initial["sha256"],
         initial["role_state_sha256"]["MASTER"], (DENSE, END_TO_END)),
    )
    rows = []
    for family, path, checkpoint_sha, master_sha, views in inputs:
        require(sha256(path) == checkpoint_sha, f"Invalid {family} complexity checkpoint")
        payload = torch.load(path, weights_only=True, map_location="cpu")
        require(state_hash(payload["state"]) == master_sha, f"Invalid {family} MASTER state")
        graph = SegmentationModel(deepcopy(payload["model_config"]), nc=7, ch=3, verbose=False)
        graph.load_state_dict({k: value for k, value in payload["state"].items() if k.startswith("model.")}, strict=True)
        graph.requires_grad_(False).eval().float()
        for view in views:
            model = deepcopy(graph)
            if family == "yolo26":
                select_prediction_view(model, view)
                if view == DENSE:
                    head = model.model[-1]
                    head.one2one_cv2 = head.one2one_cv3 = head.one2one_cv4 = None
                    head.proto.semseg = None
            with torch.no_grad():
                model.fuse(verbose=False)
                gflops = get_flops(model, imgsz=640)
            require(gflops > 0, f"Missing FLOP estimate for {family}/{view}")
            rows.append({"architecture": family, "prediction_view": view, "checkpoint_sha256": checkpoint_sha,
                         "master_state_sha256": master_sha, "parameters": sum(p.numel() for p in model.parameters()),
                         "estimated_fused_gflops": gflops})
        require(sha256(path) == checkpoint_sha, f"{family} complexity checkpoint changed")
    return {"status": "PASS", "estimator": "Ultralytics 8.4.117 THOP", "batch": 1, "imgsz": 640,
            "dtype": "FP32", "device": "CPU", "dataset_reads": 0,
            "scope": "fused native prediction graph before NMS and predicted mask composition", "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--arm-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    document = measure(args.baseline.resolve(strict=True), args.arm_root.resolve(strict=True))
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
