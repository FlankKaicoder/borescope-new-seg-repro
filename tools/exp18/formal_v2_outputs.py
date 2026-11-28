"""Same-pass VAL summaries and Last weights for the native V2 runner."""

import json
import math
from pathlib import Path

from .common import digest, require, sha256
from .protocol import require_operation
from .storage_journal import fsync_directory


def validator_arguments(frozen, mode):
    require(mode in ("STANDARD", "FIXED"), "Unknown formal VAL mode")
    return {"data": frozen["val_metadata"]["val_config_path"], "task": "segment", "split": "val", "device": "0",
            "batch": frozen["batch"], "workers": 2, "imgsz": frozen["imgsz"],
            "conf": frozen["standard_conf"] if mode == "STANDARD" else frozen["fixed_conf"],
            "iou": frozen["nms_iou"], "max_det": frozen["max_det"], "half": False, "quantize": None,
            "plots": False, "cache": False, "save_json": frozen["save_json"], "save_txt": frozen["save_txt"],
            "augment": False, "compile": False, "overlap_mask": frozen["overlap_mask"], "mask_ratio": frozen["mask_ratio"],
            "agnostic_nms": False, "single_cls": False}


def frozen_val_labels(frozen):
    from tools.exp14.a11_full_eval import polygon_metadata
    val = frozen["val_metadata"]
    cfg = Path(val["val_config_path"])
    index = Path(val["val_metadata_path"])
    require(sha256(cfg) == val["val_config_sha256"] and sha256(index) == val["val_files_sha256"]
            and json.loads(cfg.read_bytes()) == val["val_config"],
            "Formal VAL-only metadata files differ")
    root = Path(val["val_config"]["path"]).resolve(strict=True)
    rows = json.loads(index.read_bytes())["entries"]
    require(len(rows) == val["images"], "Formal VAL membership differs")
    output = {}
    for row in rows:
        files = {}
        for key, first in (("image", "images"), ("label", "labels")):
            item = row[key]
            relative = Path(item["path"])
            require(relative.parts[:2] == (first, "val") and len(relative.parts) == 3
                    and relative.name not in (".", ".."), "Frozen VAL member path escaped")
            path = root / relative
            require(path.resolve(strict=True) == path and sha256(path) == item["sha256"], "Frozen VAL member differs")
            files[key] = path
        key = str(files["image"])
        dimensions = tuple(row["dimensions"])
        require(key not in output, "Duplicate frozen VAL image")
        output[key] = {**polygon_metadata(files["label"], *dimensions), "dimensions": dimensions}
    require(sum(len(item["classes"]) for item in output.values()) == val["expected_instances"],
            "Formal VAL instance count differs")
    return output


class SummaryStats:
    """Reduce fixed-confidence counts and the historical mask-area recall bins per image."""

    def __init__(self, labels, fixed_conf):
        import numpy as np
        from tools.exp14.a11_full_eval import SizeStats
        from .data import CLASSES

        self.labels, self.fixed_conf = labels, fixed_conf
        self.identities = set()
        self.sizes = SizeStats()
        self.counts = {key: np.zeros(len(CLASSES), dtype=np.int64) for key in ("gt", "detections", "mask_tp", "box_tp")}

    def add(self, image, prediction, target, *, gt_ordinals, mask_iou, box_iou):
        import numpy as np
        from tools.exp14.a11_full_eval import native_match_pairs
        from .validation import _numpy

        require(image in self.labels and image not in self.identities, "Formal VAL summary image membership differs")
        self.identities.add(image)
        keep = _numpy(prediction["conf"]) >= self.fixed_conf
        pred = _numpy(prediction["cls"])[keep]
        gt = _numpy(target["cls"])
        mask = native_match_pairs(pred, gt, _numpy(mask_iou)[:, keep])
        box = native_match_pairs(pred, gt, _numpy(box_iou)[:, keep])
        for key, classes in (("gt", gt), ("detections", pred), ("mask_tp", gt[mask[:, 0]]), ("box_tp", gt[box[:, 0]])):
            self.counts[key] += np.bincount(classes.astype(int), minlength=len(self.counts[key]))
        self.sizes.add(gt, self.labels[image]["areas"][list(gt_ordinals)], mask)

    def report(self):
        from .data import CLASSES
        require(self.identities == set(self.labels), "Formal VAL summary is missing frozen images")
        counts = dict(self.counts)
        for role in ("mask", "box"):
            counts[role + "_fp"] = counts["detections"] - counts[role + "_tp"]
            counts[role + "_fn"] = counts["gt"] - counts[role + "_tp"]
        return {"fixed_counts": {"overall": {key: int(value.sum()) for key, value in counts.items()},
                                 "per_class": [{"id": i, "class": name,
                                                **{key: int(value[i]) for key, value in counts.items()}}
                                               for i, name in enumerate(CLASSES)]},
                "size_recall": self.sizes.report()}


class NativeValidation:
    def __init__(self, protocol, frozen, scratch, guard):
        require_operation("evaluate", protocol)
        self.protocol, self.frozen, self.scratch, self.guard = protocol, frozen, scratch, guard
        self.labels = None

    def __call__(self, clone, *, epoch, role, mode):
        require_operation("evaluate", self.protocol)
        require(epoch in self.frozen["epochs"] and role in ("MASTER", "EMA"), "VAL job escaped the frozen schedule")
        args = validator_arguments(self.frozen, mode)
        from unittest.mock import patch
        import torch
        from tools.exp14.a11_full_eval import MATCH_IOU, SIZE_THRESHOLDS
        from .data import CLASSES
        from .validation import make_observed_validator

        with self.guard.val_reads():
            if self.labels is None:
                self.labels = frozen_val_labels(self.frozen)
            summary = SummaryStats(self.labels, self.frozen["fixed_conf"])
            with patch("ultralytics.engine.validator.callbacks.add_integration_callbacks"), patch(
                    "ultralytics.data.utils.check_font", return_value=None):
                validator_type = make_observed_validator(self.protocol, summary, expected_labels=self.labels,
                                                         cache_directory=self.scratch)
                validator = validator_type(save_dir=self.scratch, args=args)
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                try:
                    metrics = validator(model=clone)
                finally:
                    # The native loader repeats batches and retains its worker pool.
                    if validator.dataloader is not None:
                        validator.dataloader.close()
                        validator.dataloader = None
        nt = validator.metrics.nt_per_class
        require(validator.seen == self.frozen["val_metadata"]["images"]
                and int(nt.sum()) == self.frozen["val_metadata"]["expected_instances"]
                and all(math.isfinite(float(v)) for v in metrics.values()), "Formal VAL metrics are nonfinite or population differs")
        box, mask = validator.metrics.box, validator.metrics.seg
        box_ids, seg_ids = list(box.ap_class_index), list(mask.ap_class_index)
        require(box_ids == seg_ids, "Box/Mask native AP class domains differ")
        per_class = []
        for index, name in enumerate(CLASSES):
            if index in box_ids:
                pos = box_ids.index(index)
                box_ap, mask_ap = float(box.ap[pos]), float(mask.ap[pos])
            else:
                require(not box_ids or not nt[index], "Native metrics omitted a present VAL class")
                box_ap = mask_ap = 0.0
            per_class.append({"id": index, "class": name, "support": int(nt[index]),
                              "box_ap50_95": box_ap, "mask_ap50_95": mask_ap})
        return {"schema": "EXP18_VAL_METRICS_V1", "images": int(validator.seen), "instances": int(nt.sum()),
                "box_map": float(box.map), "mask_map": float(mask.map),
                "box_precision": float(box.mp), "box_recall": float(box.mr),
                "mask_precision": float(mask.mp), "mask_recall": float(mask.mr),
                "macro7_mask_map": sum(row["mask_ap50_95"] for row in per_class) / len(CLASSES),
                "per_class": per_class, **summary.report(),
                "configuration": {**args, "precision": self.frozen["precision"], "fixed_conf": self.frozen["fixed_conf"],
                                  "matching_iou": MATCH_IOU, "size_thresholds": list(SIZE_THRESHOLDS)}}


def last_v2(root, spec, record, *, bindings, max_bytes):
    """Export CPU FP32 native weights from the sealed endpoint, without inference."""
    from .checkpoint import state_hash
    from .model import TRAINING_ONLY_PREFIXES
    from .storage_assets import make_last
    from .storage_v2 import verify_receipt
    import torch

    require(record["bindings"] == bindings and spec["step"] == record["position"]["global_update"] == 4200
            and state_hash(record) == spec["receipt"]["state_sha256"], "Last source is not the exact E200 checkpoint")
    arms = {"MASTER": record["state"], "EMA": record["ema"]["state"]}
    output = {}
    for role, source in arms.items():
        require(state_hash(source) == spec["role_state_sha256"][role], "Last role differs from V2 checkpoint receipt")
        state = {n: p for n, p in source.items() if not n.startswith(TRAINING_ONLY_PREFIXES)}
        require(state and all(t.device.type == "cpu" and (not t.is_floating_point() or t.dtype == torch.float32)
                              for t in state.values()), "Last weights must be native CPU FP32")
        metadata = {"bindings": bindings, "epoch": 200, "checkpoint_sha256": spec["receipt"]["sha256"],
                    "full_role_sha256": spec["role_state_sha256"][role], "native_state_sha256": state_hash(state),
                    "model_config": record["model_config"], "class_names": record["class_names"]}
        folder = root / "artifacts"
        path, marker = folder / f"last_{role.lower()}.pt", folder / f"last_{role.lower()}.receipt.json"
        if path.exists() or marker.exists() or path.is_symlink() or marker.is_symlink():
            receipt = json.loads(marker.read_bytes()) if marker.is_file() and not marker.is_symlink() else {}
            require(digest(receipt.get("metadata")) == digest(metadata) and receipt["payload"]["file"] == path.name,
                    "Partial or conflicting Last preserved; HOLD")
            verify_receipt(folder, receipt["payload"])
            result = receipt["payload"]
        else:
            result = make_last(folder, role, state, metadata, max_bytes=max_bytes)
            from .common import write_json_exclusive
            write_json_exclusive(marker, {"payload": result, "metadata": metadata})
            fsync_directory(folder)
        output[role] = result
    return output
