"""Future CUDA VAL-only capture. Default is an offline plan. Never starts training.

After separate authorization, use one invocation per arm in the Phase 5 runtime.
Redirect stdout as *binary* into a new private Windows file via subprocess.run.
No image, prediction or annotation file is written to the inference host.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


PLAN = Path(__file__).resolve().parents[3] / "results/pcss_phase6/evaluation/replay_plan.csv"
METRICS_SHA = "974116d855398c48cd4cb30919b5ee424f8eaf555198086d7d5dc3068bc71ce2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    payload = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(payload).hexdigest() == "f78d5df7f279afdadeeee7af3d5a963afe54109f34d55f850c33a45a0ec2f917",
            "Replay manifest differs from the verified formal arms")
    return {r["arm"]: r for r in csv.DictReader(io.StringIO(payload.decode()))}


def capture_factory(base_factory, records):
    """Wrap the historical same-pass reducer. Keep native order, including empty images."""
    import numpy as np
    from tools.exp18.validation import _numpy, native_match_identities

    def factory(protocol, summary, **kwargs):
        base = base_factory(protocol, summary, **kwargs)
        original = summary.add

        class Capture(base):
            def _process_batch(self, prediction, target):
                item = {}

                def keep(image, pred, gt, *, gt_ordinals, mask_iou, box_iou):
                    original(image, pred, gt, gt_ordinals=gt_ordinals, mask_iou=mask_iou, box_iou=box_iou)
                    require(not item, "Expected one summary update per image")
                    empty = len(pred["cls"]) == 0
                    item.update(
                        image_id=hashlib.sha256(Path(image).stem.encode("utf-8")).hexdigest(),
                        gt_ordinals=np.asarray(gt_ordinals, dtype=np.int64),
                        gt_area=summary.labels[image]["areas"][list(gt_ordinals)],
                        target_cls=_numpy(gt["cls"]).copy(),
                        pred_cls=np.zeros(0) if empty else _numpy(pred["cls"]).copy(),
                        conf=np.zeros(0) if empty else _numpy(pred["conf"]).copy(),
                        thresholds=_numpy(self.iouv).copy(), box_iou=_numpy(box_iou).copy(),
                        mask_iou=_numpy(mask_iou).copy(),
                    )
                    for source, name in ((pred, "pred"), (gt, "gt")):
                        masks = _numpy(source["masks"])
                        require(np.all((masks == 0) | (masks == 1)), "Binary masks required")
                        item[name+"_mask_shape"] = np.asarray(masks.shape, dtype=np.int64)
                        item[name+"_mask_bits"] = np.packbits(masks.astype(np.uint8), bitorder="little")

                with patch.object(summary, "add", keep):
                    native = super()._process_batch(prediction, target)
                require(len(item) > 0, "Missing image")
                for domain, key in (("mask", "tp_m"), ("box", "tp")):
                    correct, _ = native_match_identities(item["pred_cls"], item["target_cls"],
                                                        item[domain+"_iou"], item["thresholds"].tolist())
                    require(np.array_equal(correct, native[key]), "Native matching identity mismatch")
                    item[key] = np.array(native[key], copy=True)
                records.append(item)
                return native

        return Capture
    return factory


def ap_matrix(records, domain):
    """Use pinned native sorting and matching. NaN rows represent missing GT classes."""
    import numpy as np
    from ultralytics.utils.metrics import ap_per_class

    fields = ("tp_m" if domain == "mask" else "tp", "conf", "pred_cls", "target_cls")
    stats = [np.concatenate([item[name] for item in records]) for name in fields]
    ap, indices = ap_per_class(*stats, plot=False)[5:7]
    full = np.full((7, 10), np.nan)
    full[indices] = ap
    return full


def capture(args, expected):
    from tools.exp18 import validation
    from tools.pcss_phase5 import paper_val

    records = []
    args.view = paper_val.DENSE
    select = paper_val.select_best

    def bound_selection(*s_args, **kwargs):
        checkpoint, dense, ref, sealed = select(*s_args, **kwargs)
        require(checkpoint["sha256"] == expected["checkpoint_sha256"]
                and checkpoint["epoch"] == int(expected["epoch"])
                and checkpoint["role_state_sha256"]["MASTER"] == expected["state_sha256"]
                and dense["sha256"] == ref["sha256"] == expected["receipt_sha256"]
                and sealed["evaluation_sha256"] == expected["evaluation_sha256"], "Unexpected Best identity")
        return checkpoint, dense, ref, sealed

    with patch.object(validation, "make_observed_validator",
                      capture_factory(validation.make_observed_validator, records)), \
            patch.object(paper_val, "select_best", bound_selection):
        result = paper_val.produce(args)

    import numpy as np
    import ultralytics.utils.metrics as metrics
    from tools.exp18.common import sha256

    require(sha256(Path(metrics.__file__)) == METRICS_SHA, "Reducer source mismatch")
    receipt = json.loads(result.read_bytes())
    require(receipt["status"] == "PASS" and receipt["evaluation_sha256"] == expected["evaluation_sha256"]
            and len(records) == len({r["image_id"] for r in records}) == 154, "Incomplete replay")
    arrays = {}
    for domain in ("box", "mask"):
        ap = ap_matrix(records, domain)
        require(abs(ap.mean() - float(expected[domain+"_map"])) <= 1e-12, "AP reconstruction failed")
        arrays["ap_"+domain] = ap
    arrays["receipt"] = np.array(json.dumps(receipt, sort_keys=True))
    for i, item in enumerate(records):
        arrays.update({f"{i:03d}_"+name: value for name, value in item.items()})
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run only with independent VAL authorization")
    parser.add_argument("--arm-root", type=Path)
    parser.add_argument("--formal-exit", type=Path)
    parser.add_argument("--frozen-protocol", type=Path)
    parser.add_argument("--output", type=Path, help="New independent directory for aggregate replay receipts")
    args = parser.parse_args()
    manifest = plan()
    if not args.execute:
        print(json.dumps(manifest, indent=2))
        return
    require(args.arm_root and args.output and args.frozen_protocol, "Missing explicit VAL paths")
    require(args.arm_root.name in manifest and not sys.stdout.isatty(), "Use one approved arm and a binary pipe")
    for path in (args.arm_root, args.formal_exit, args.frozen_protocol, args.output):
        if path is not None:
            require(path.absolute() == path.resolve() and not {"train", "training", "test", "testing"}.intersection(
                p.casefold() for p in path.resolve().parts), "Expected canonical experiment paths only")
    # Isolate all native stdout, including imports and loader workers, from private binary output.
    sys.stdout.flush()
    binary = os.dup(1)
    os.dup2(2, 1)
    with os.fdopen(binary, "wb") as stream:
        payload = capture(args, manifest[args.arm_root.name])
        print("private_npz_sha256", hashlib.sha256(payload).hexdigest(), "bytes", len(payload), file=sys.stderr)
        stream.write(payload)


if __name__ == "__main__":
    main()
