"""Run both sealed YOLO26 prediction views with the accepted native VAL reducer."""
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.exp18.storage_v2 import owned_file, relative_receipt
from tools.pcss_v04 import pilot_report, pilot_val


ARMS = ("j0", "j1", "pcss")
EPOCHS = tuple(range(5, 201, 5))
DENSE = "one_to_many"
END_TO_END = "one_to_one"
EVALUATOR_SHA256 = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"


def frozen_evaluator(frozen):
    evaluator = pilot_val._frozen_evaluator(frozen)
    require(digest(evaluator) == EVALUATOR_SHA256, "Phase 5 evaluation differs from the accepted YOLO11 evaluator")
    return evaluator


def select_prediction_view(model, view):
    """Select a view on an unfused inference clone, before Ultralytics wraps it."""
    require(view in (DENSE, END_TO_END) and not model.training, "Prediction view selection requires an inference clone")
    head = model.model[-1]
    require(type(head).__name__ == "Segment26"
            and all(getattr(head, key, None) is not None for key in ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3",
                                                                    "one2one_cv4")),
            "Expected YOLO26 Segment26 with both unfused prediction heads")
    end_to_end = view == END_TO_END
    model.end2end = end_to_end
    model.set_head_attr(max_det=300, agnostic_nms=False)
    require(model.end2end is end_to_end and head.end2end is end_to_end and head.max_det == 300
            and head.agnostic_nms is False, "YOLO26 prediction view did not reach the segmentation head")
    return model


def endpoint_selection(endpoint, role, choice):
    require(role in pilot_val.ROLES and choice in ("BEST", "LAST"), "Unknown role or endpoint")
    job = role + "_STANDARD"
    if choice == "BEST":
        item = endpoint["best"][role]
        return item["checkpoint"], item["val_receipt"]
    return endpoint["checkpoint"], pilot_report.val_jobs(endpoint["val"])[job]


class Phase5Validation(pilot_val.PilotValidation):
    """Primary per-five-epoch dense VAL and separately sealed E2E endpoint VAL."""

    def __init__(self, *, output, scratch, frozen, guard, bindings):
        require(bindings.get("prediction_view", DENSE) == DENSE, "Phase 5 primary view must remain one-to-many")
        with patch.multiple(pilot_val, ARMS=ARMS, EPOCHS=EPOCHS):
            super().__init__(output=output, scratch=scratch, frozen=frozen, guard=guard,
                             bindings={**bindings, "prediction_view": DENSE})
        require(self.evaluator_sha256 == EVALUATOR_SHA256, "Phase 5 evaluator fingerprint differs")

    def run_epoch(self, adapter, *, epoch, checkpoint_path, role_state_sha256):
        with patch.multiple(pilot_val, ARMS=ARMS, EPOCHS=EPOCHS):
            return super().run_epoch(adapter, epoch=epoch, checkpoint_path=checkpoint_path, role_state_sha256=role_state_sha256)

    def _run_pass(self, adapter, epoch, role, mode, *, view=DENSE):
        validation = pilot_val.native_validation
        isolated = validation._run_isolated
        original_factory = validation.make_observed_validator

        def select_clone(callback, state, *, epoch, role):
            def evaluate(clone, *, epoch, role):
                select_prediction_view(clone, view)
                return callback(clone, epoch=epoch, role=role)
            return isolated(evaluate, state, epoch=epoch, role=role)

        def checked_factory(*args, **kwargs):
            base = original_factory(*args, **kwargs)

            class ViewValidator(base):
                def init_metrics(self, model):
                    super().init_metrics(model)
                    require(self.end2end is (view == END_TO_END), "Native VAL backend selected a different YOLO26 view")

            return ViewValidator

        with (patch.object(validation, "_run_isolated", select_clone),
              patch.object(validation, "make_observed_validator", checked_factory),
              patch.object(pilot_val, "EPOCHS", EPOCHS)):
            return super()._run_pass(adapter, epoch, role, mode)

    def run_endpoint_view(self, adapter, *, endpoint, role, choice):
        """Use a restored endpoint adapter and write one separate E2E receipt per unique role/epoch/mode."""
        from tools.exp18.checkpoint import _tree, state_hash

        checkpoint, primary_ref = endpoint_selection(endpoint, role, choice)
        epoch = checkpoint["epoch"]
        require(epoch in EPOCHS and (choice != "LAST" or epoch == 200), "E2E endpoint escaped the frozen schedule")
        source = adapter.model if role == "MASTER" else adapter.ema.ema
        committed = pilot_report.receipt_path(self.arm_root, checkpoint)
        require(committed.parent == self.arm_root / "checkpoints"
                and state_hash(_tree(source.state_dict(), native=True)) == checkpoint["role_state_sha256"][role],
                "E2E adapter did not restore the requested role checkpoint")
        job = role + "_STANDARD"
        primary = pilot_report.read_json(pilot_report.receipt_path(self.arm_root, primary_ref))
        pilot_report.validate_val(primary, checkpoint, epoch, job, self.bindings)
        require(primary["binding"]["prediction_view"] == DENSE, "Missing same-checkpoint dense Standard VAL")
        out = self.arm_root / "val_e2e"
        out.mkdir(exist_ok=True)
        require(out.resolve(strict=True) == out, "E2E evidence directory escaped the arm root")
        fsync_directory(self.arm_root)
        refs = {}
        arm_binding = {**self.bindings, "prediction_view": END_TO_END,
                       "same_checkpoint_dense_standard_receipt_sha256": primary_ref["sha256"]}
        for mode in pilot_report.MODES:
            job = f"{role}_{mode}"
            tag = f"{epoch:03d}_{job}.json"
            begin, receipt = out / ("begin_" + tag), out / ("validation_" + tag)
            binding = {**primary["binding"], **arm_binding, "mode": mode}
            if not receipt.exists():
                require(not begin.exists(), "E2E job began without a committed result; HOLD without a duplicate pass")
                write_json_exclusive(begin, binding)
                fsync_directory(out)
                evaluation = self._run_pass(adapter, epoch, role, mode, view=END_TO_END)
                write_json_exclusive(receipt, {"binding": binding, "evaluator": self.evaluator,
                                               "evaluation": evaluation, "evaluation_sha256": digest(evaluation)})
                fsync_directory(out)
            saved = pilot_report.read_json(owned_file(out, receipt.name))
            require(pilot_report.read_json(owned_file(out, begin.name)) == binding
                    and saved["binding"] == binding and saved["evaluator"] == self.evaluator,
                    "E2E VAL receipt binding changed")
            pilot_report.validate_val(saved, checkpoint, epoch, job, arm_binding)
            ref = relative_receipt(out, receipt)
            ref["file"] = "val_e2e/" + ref["file"]
            refs[job] = ref
        require(sha256(committed) == checkpoint["sha256"], "E2E evaluation changed the checkpoint")
        return refs
