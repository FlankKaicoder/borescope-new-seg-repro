"""Four scheduled native EXP18 VAL passes for each committed PCSS Pilot boundary."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from unittest.mock import patch

from tools.exp18 import formal_v2_outputs as native_output, validation as native_validation
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.data import CLASSES
from tools.exp18.formal_preflight import VAL_FILES_SHA
from tools.exp18.protocol import require_operation as require_exp18_operation
from tools.exp18.storage_journal import fsync_directory
from tools.exp18.storage_v2 import owned_file, relative_receipt


EPOCHS = tuple(range(5, 51, 5))
JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
ROLES = ("MASTER", "EMA")
ARMS = ("pilot_a", "pilot_an")
FROZEN_EVAL_COMMIT = "41e09feb84f53938ef4a15503167272c7c44e05f"
FROZEN_EVAL_SOURCES = {
    "tools/exp18/formal_v2_outputs.py": "80c730a8261b194649f000e71a2e5a99e133db3a4d0eeb6a35fb14726a640886",
    "tools/exp18/validation.py": "6f00975c3301e5bbe5c641d27d9d95dd7f244e78a98d857b5fecd670b8a435b5",
    "tools/exp14/a11_full_eval.py": "7a6fc016ac69e8ea0293403c77f5f62df7229f630d9657c4b2e247a2b9dddc46",
    "tools/exp17/formal/rng.py": "a88c614be51e62900f6b9dcb2a07e3d120f4d84445855c1bc40d84b458e0c9df",
}


def _lf_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _frozen_evaluator(frozen):
    from tools.exp14 import a11_full_eval
    from tools.exp17.formal import rng
    import ultralytics

    val = frozen["val_metadata"]
    cfg = val["val_config"]
    require(frozen["split"] == "val" and frozen["epochs"] == list(range(5, 201, 5))
            and frozen["imgsz"] == 640 and frozen["batch"] == 32 and frozen["precision"] == "FP32"
            and frozen["standard_conf"] == .001 and frozen["fixed_conf"] == .25 and frozen["nms_iou"] == .70
            and frozen["max_det"] == 300 and frozen["mask_ratio"] == 4 and frozen["overlap_mask"] is True
            and frozen["save_json"] is False and frozen["save_txt"] is False and cfg["train"] is None
            and cfg["val"] == "images/val" and "test" not in cfg and tuple(cfg["names"]) == CLASSES
            and val["val_files_sha256"] == VAL_FILES_SHA and val["images"] == 154 and val["expected_instances"] == 296,
            "PCSS must use the locked EXP18 FP32 VAL-only configuration")
    modules = (native_output, native_validation, a11_full_eval, rng)
    for module, (name, expected) in zip(modules, FROZEN_EVAL_SOURCES.items(), strict=True):
        require(_lf_sha(module.__file__) == expected, "Native EXP18 VAL worker-fix source changed: " + name)
    framework = Path(ultralytics.__file__).parent
    require(ultralytics.__version__ == "8.4.117" and frozen["framework_source_sha256"],
            "Unexpected native validation framework")
    for name, expected in frozen["framework_source_sha256"].items():
        require(sha256(framework / name) == expected, "Locked framework source changed: " + name)
    return {"native_commit": FROZEN_EVAL_COMMIT, "native_source_sha256_lf": FROZEN_EVAL_SOURCES,
            "locked_val_config_sha256": digest(frozen), "framework_sources_sha256": frozen["framework_source_sha256"],
            "pilot_wrapper_sha256_lf": _lf_sha(__file__)}


def _native_metric_details(metrics):
    box, mask = metrics.box, metrics.seg
    box_ids = list(map(int, box.ap_class_index))
    require(box_ids == list(map(int, mask.ap_class_index)), "Native Box/Mask class indices differ")
    positions = {class_id: position for position, class_id in enumerate(box_ids)}
    rows = [{} for _ in CLASSES]
    details = {"per_class": rows}
    for metric, prefix in ((box, "box"), (mask, "mask")):
        details[f"{prefix}_map50"] = float(metric.map50)
        for class_id, row in enumerate(rows):
            position = positions.get(class_id)
            for field, values in (("ap50", metric.ap50), ("precision", metric.p), ("recall", metric.r)):
                value = float(values[position]) if position is not None else 0.
                require(math.isfinite(value), "Native per-class VAL metric is nonfinite")
                row[f"{prefix}_{field}"] = value
    return details


def _enrich(summary, details):
    def precision_recall(row):
        for item in ("box", "mask"):
            tp, fp, fn = (row[f"{item}_{key}"] for key in ("tp", "fp", "fn"))
            row[f"{item}_precision"] = tp / (tp + fp) if tp + fp else None
            row[f"{item}_recall"] = tp / (tp + fn) if tp + fn else None

    for key in ("box_map50", "mask_map50"):
        require(math.isfinite(details[key]), "Native VAL AP50 is nonfinite")
        summary[key] = details[key]
    for row in summary["per_class"]:
        row.update(details["per_class"][row["id"]])
    fixed = summary["fixed_counts"]
    precision_recall(fixed["overall"])
    for row in fixed["per_class"]:
        precision_recall(row)
    tip_id = CLASSES.index("Tip curl")
    summary["tip_curl"] = {"native": summary["per_class"][tip_id], "fixed": fixed["per_class"][tip_id]}
    return summary


class PilotValidation:
    """Allow exactly one pass per scheduled job, against a committed native state."""

    def __init__(self, *, output, scratch, frozen, guard, bindings):
        self.output, self.scratch = Path(output).absolute(), Path(scratch).absolute()
        self.arm_root = self.output.parent
        require(self.output.name == "val" and self.scratch.parent == self.arm_root
                and self.scratch != self.output and self.scratch.name != "checkpoints"
                and self.output.resolve() == self.output and self.scratch.resolve() == self.scratch,
                "VAL receipts and evaluator scratch must belong to the independent Pilot arm")
        require(bindings.get("arm_id") in ARMS and _is_sha(bindings.get("approval_sha256"))
                and callable(getattr(guard, "val_reads", None)), "Independent Pilot VAL approval and I/O scope required")
        self.frozen = deepcopy(frozen)
        self.evaluator = _frozen_evaluator(self.frozen)
        self.evaluator_sha256 = digest(self.evaluator)
        self.bindings, self.guard = deepcopy(bindings), guard
        self.token = object()
        self.validator = None
        for directory in (self.output, self.scratch):
            directory.mkdir(exist_ok=True)
        fsync_directory(self.arm_root)

    def _run_pass(self, adapter, epoch, role, mode):
        original_factory = native_validation.make_observed_validator
        same_pass_details = []

        def require_pilot_pass(operation, protocol):
            if protocol is self.token:
                require(operation == "evaluate" and epoch in EPOCHS and role + "_" + mode in JOBS,
                        "Operation escaped the authorized Pilot VAL job")
            else:
                require_exp18_operation(operation, protocol)

        def observed_validator(*args, **kwargs):
            base = original_factory(*args, **kwargs)

            class ReportedValidator(base):
                def __call__(self, *args, **kwargs):
                    result = super().__call__(*args, **kwargs)
                    same_pass_details.append(_native_metric_details(self.metrics))
                    return result

            return ReportedValidator

        with (patch.object(native_output, "require_operation", require_pilot_pass),
              patch.object(native_validation, "require_operation", require_pilot_pass),
              patch.object(native_validation, "make_observed_validator", observed_validator)):
            require_pilot_pass("evaluate", self.token)
            if self.validator is None:
                self.validator = native_output.NativeValidation(self.token, self.frozen, self.scratch, self.guard)

            def evaluate(clone, *, epoch, role):
                result = self.validator(clone, epoch=epoch, role=role, mode=mode)
                require(len(same_pass_details) == 1, "Expected precisely one native VAL pass")
                return _enrich(result, same_pass_details[0])

            return native_validation._run_isolated(evaluate, adapter, epoch=epoch, role=role)

    def _publish(self, path, payload):
        write_json_exclusive(path, payload)
        fsync_directory(self.output)

    def run_epoch(self, adapter, *, epoch, checkpoint_path, role_state_sha256):
        """Return four receipts relative to the arm root; completed passes are reused."""
        from tools.exp18.checkpoint import _tree, state_hash

        require(type(epoch) is int and epoch in EPOCHS and set(role_state_sha256) == set(ROLES)
                and all(_is_sha(value) for value in role_state_sha256.values()), "VAL boundary escaped the Pilot schedule")
        checkpoint = Path(checkpoint_path).absolute()
        require(checkpoint.parent == self.arm_root / "checkpoints" and checkpoint.suffix == ".pt"
                and checkpoint.resolve(strict=True) == checkpoint and checkpoint.is_file(), "Pilot boundary checkpoint escaped its arm")
        checkpoint_sha = sha256(checkpoint)
        sources = {"MASTER": adapter.model, "EMA": adapter.ema.ema}
        require(all(state_hash(_tree(model.state_dict(), native=True)) == role_state_sha256[role]
                    for role, model in sources.items()), "Live role state differs from the committed Pilot checkpoint")
        receipts = {}
        for job in JOBS:
            role, mode = job.split("_")
            suffix = f"{epoch:03d}_{job}.json"
            begin, result = self.output / ("begin_" + suffix), self.output / ("validation_" + suffix)
            binding = {**self.bindings, "split": "VAL", "epoch": epoch, "step": 21 * epoch, "role": role, "mode": mode,
                       "checkpoint_sha256": checkpoint_sha, "evaluation_state_sha256": role_state_sha256[role],
                       "evaluator_sha256": self.evaluator_sha256, "val_files_sha256": self.frozen["val_metadata"]["val_files_sha256"]}
            if result.exists():
                require(json.loads(owned_file(self.output, begin.name).read_bytes()) == binding,
                        "Committed Pilot VAL job claim changed")
                saved = json.loads(owned_file(self.output, result.name).read_bytes())
                require(saved["binding"] == binding and saved["evaluator"] == self.evaluator
                        and saved["evaluation_sha256"] == digest(saved["evaluation"]), "Pilot VAL receipt identity changed")
            else:
                require(not begin.exists(), "Pilot VAL job began without a committed result; HOLD without a duplicate pass")
                self._publish(begin, binding)
                evaluation = self._run_pass(adapter, epoch, role, mode)
                self._publish(result, {"binding": binding, "evaluator": self.evaluator,
                                       "evaluation": evaluation, "evaluation_sha256": digest(evaluation)})
            receipt = relative_receipt(self.output, result)
            receipt["file"] = "val/" + receipt["file"]
            receipts[job] = receipt
        require(sha256(checkpoint) == checkpoint_sha, "Pilot evaluation changed its input Checkpoint")
        marker = self.output / f"epoch_{epoch:03d}.json"
        boundary = {"epoch": epoch, "checkpoint_sha256": checkpoint_sha, "split": "VAL", "jobs": receipts}
        if marker.exists():
            require(json.loads(owned_file(self.output, marker.name).read_bytes()) == boundary,
                    "Pilot VAL epoch receipt changed")
        else:
            self._publish(marker, boundary)
        return receipts
