"""Phase 6. Record dense STANDARD outputs inside each original FP32 VAL pass, with immutable evidence."""
from hashlib import sha256 as hasher
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from scripts.pcss_phase6.evaluation import replay
from tools.exp18 import validation as native
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.formal_preflight import VAL_FILES_SHA
from tools.exp18.storage_journal import fsync_directory
from tools.exp18.storage_v2 import owned_file, relative_receipt
from tools.pcss_phase5.eval import DENSE, EPOCHS, EVALUATOR_SHA256, Phase5Validation

ROLES = ("MASTER", "EMA")
GEOMETRY = dict(boxes="xyxy, continuous pixels in the post-letterbox network image",
                shapes="ori_shape and net_shape in (height,width)",
                ratio_pad="((scale_y,scale_x),(left,top)) from the native validator",
                masks="native binary overlap raster at stride 4, packbits little, row-major",
                assignment="GT rows in native order. gt_ordinals identifies the source annotation",
                predictions="post-NMS per-image order, including empty images")
FIELDS = ("image_id", "gt_ordinals", "gt_area", "target_cls", "pred_cls", "conf", "thresholds",
          "box_iou", "mask_iou", "pred_mask_shape", "pred_mask_bits", "gt_mask_shape", "gt_mask_bits",
          "tp_m", "tp", "pred_xyxy", "gt_xyxy", "ori_shape", "net_shape", "ratio_pad")


def _factory(original, records):
    # The existing capture verifies TP matrices against the native processor in the same call.
    captured = replay.capture_factory(original, records)

    def factory(*args, **kwargs):
        base = captured(*args, **kwargs)

        class Observed(base):
            def _process_batch(self, prediction, target):
                n = len(records)
                result = super()._process_batch(prediction, target)
                require(len(records) == n + 1, "Expected exactly one prediction row")
                records[-1].update(pred_xyxy=native._numpy(prediction["bboxes"]).copy(),
                                   gt_xyxy=native._numpy(target["bboxes"]).copy(),
                                   ori_shape=np.asarray(target["ori_shape"], dtype=np.int64),
                                   net_shape=np.asarray(target["imgsz"], dtype=np.int64),
                                   ratio_pad=np.asarray(target["ratio_pad"], dtype=np.float64))
                return result

        return Observed
    return factory


def _row_hash(row):
    h = hasher()
    require(set(row) == set(FIELDS), "Prediction schema changed")
    for key in FIELDS:
        a = np.asarray(row[key])
        require(not a.dtype.hasobject, "Object array in prediction archive")
        h.update(json.dumps([key, a.dtype.str, list(a.shape), a.nbytes]).encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def _unpack(row, which, count):
    shape, bits = row[which+"_mask_shape"], row[which+"_mask_bits"]
    require(shape.shape == (3,) and shape[0] == count and (shape[1:] > 0).all()
            and np.array_equal(shape[1:]*4, row["net_shape"])
            and bits.dtype == np.uint8 and bits.shape == ((int(np.prod(shape))+7)//8,), "Mask encoding")
    data = np.unpackbits(bits, bitorder="little", count=int(np.prod(shape)))
    require(np.array_equal(bits, np.packbits(data, bitorder="little")), "Nonzero mask padding")
    return data.reshape(tuple(shape))


def _deep_row(row):
    g, p = len(row["target_cls"]), len(row["pred_cls"])
    gt, pred = row["gt_xyxy"], row["pred_xyxy"]
    masks_gt = _unpack(row, "gt", g)
    masks_pred = _unpack(row, "pred", p)
    for i, (box, mask) in enumerate(zip(gt, masks_gt, strict=True)):
        inter = np.logical_and(mask, masks_pred).sum((1, 2))
        union = np.logical_or(mask, masks_pred).sum((1, 2))
        require(np.allclose(inter / np.maximum(union, 1), row["mask_iou"][i], atol=1e-6, rtol=0),
                "Raster IoU mismatch")
        delta = np.minimum(box[2:], pred[:, 2:]) - np.maximum(box[:2], pred[:, :2])
        intersection = np.maximum(0, delta).prod(axis=1)
        union = (box[2:]-box[:2]).prod() + (pred[:, 2:]-pred[:, :2]).prod(axis=1) - intersection
        require(np.allclose(intersection / (union+1e-7), row["box_iou"][i], atol=2e-6, rtol=0),
                "Box IoU mismatch")
    for domain, field in (("box", "tp"), ("mask", "tp_m")):
        assignment, _ = native.native_match_identities(row["pred_cls"], row["target_cls"],
                                                       row[domain+"_iou"], row["thresholds"].tolist())
        require(np.array_equal(assignment, row[field]), "TP replay mismatch")


def _index(rows, deep=False):
    index = []
    for i, row in enumerate(rows):
        g, p = len(row["target_cls"]), len(row["pred_cls"])
        ident = str(row["image_id"])
        require(re.fullmatch("[0-9a-f]{64}", ident) and len(row["gt_area"]) == g
                and sorted(row["gt_ordinals"].tolist()) == list(range(g)) and p <= 300
                and row["gt_xyxy"].shape == (g, 4) and row["pred_xyxy"].shape == (p, 4)
                and row["net_shape"].shape == row["ori_shape"].shape == (2,)
                and (row["net_shape"] > 0).all() and (row["ori_shape"] > 0).all()
                and row["ratio_pad"].shape == (2, 2) and (row["ratio_pad"][0] > 0).all()
                and (row["ratio_pad"][1] >= 0).all() and row["conf"].shape == (p,)
                and np.all(row["conf"][:-1] >= row["conf"][1:]) and np.all((row["conf"] >= .001) & (row["conf"] <= 1))
                and row["box_iou"].shape == row["mask_iou"].shape == (g, p)
                and row["tp"].shape == row["tp_m"].shape == (p, 10)
                and row["thresholds"].shape == (10,) and np.allclose(row["thresholds"], np.linspace(.5, .95, 10))
                and all(np.isfinite(row[k]).all() for k in FIELDS if k != "image_id"), "Prediction data or geometry")
        if deep:
            _deep_row(row)
        index.append(dict(index=i, image_id=ident, sha256=_row_hash(row), gt=g, detections=p))
    require(len(rows) == len({r["image_id"] for r in index}) == 154 and sum(x["gt"] for x in index) == 296,
            "Prediction coverage")
    return index


def _aps(rows, evaluation):
    import ultralytics.utils.metrics as metrics
    require(sha256(metrics.__file__) == replay.METRICS_SHA, "Native AP implementation changed")
    arrays = {}
    for domain in ("mask", "box"):
        ap = replay.ap_matrix(rows, domain)
        targets = [row[domain+"_ap50_95"] for row in evaluation["per_class"]]
        require(ap.shape == (7, 10) and np.isfinite(ap).all()
                and abs(ap.mean() - evaluation[domain+"_map"]) <= 1e-12
                and abs(ap[:, 0].mean() - evaluation[domain+"_map50"]) <= 1e-12
                and np.allclose(ap.mean(1), targets, atol=1e-12, rtol=0), "Native AP replay differs")
        arrays["ap_"+domain] = ap
    return arrays


def _identity(root, epoch, role):
    name = f"{epoch:03d}_{role}_STANDARD.json"
    directory = root / "val"
    file = owned_file(directory, "validation_"+name)
    result = json.loads(file.read_bytes())
    b = result["binding"]
    require(json.loads(owned_file(directory, "begin_"+name).read_bytes()) == b and b["split"] == "VAL"
            and b["epoch"] == epoch and b["step"] == epoch*21 and b["role"] == role
            and b["mode"] == "STANDARD" and b["prediction_view"] == DENSE and b["val_files_sha256"] == VAL_FILES_SHA
            and b["evaluator_sha256"] == digest(result["evaluator"]) == EVALUATOR_SHA256
            and result["evaluation_sha256"] == digest(result["evaluation"]), "Native receipt changed")
    metrics = result["evaluation"]
    record = dict(schema="PCSS_PHASE6_DENSE_STANDARD_V1", status="PASS", split="VAL", TEST=0, epoch=epoch,
                  role=role, arm=b["arm_id"], mode="STANDARD", prediction_view=DENSE, binding_sha256=digest(b),
                  checkpoint_sha256=b["checkpoint_sha256"], role_state_sha256=b["evaluation_state_sha256"],
                  formal_standard_val_receipt_sha256=sha256(file), val_files_sha256=b["val_files_sha256"],
                  evaluator_sha256=b["evaluator_sha256"], evaluation_sha256=result["evaluation_sha256"],
                  box_map=metrics["box_map"], mask_map=metrics["mask_map"], geometry=GEOMETRY)
    return record, metrics


def _archive(root, epoch, role, rows):
    directory = root / "predictions"
    name = f"{epoch:03d}_{role}"
    receipt, metrics = _identity(root, epoch, role)
    index = _index(rows)
    receipt["image_index_sha256"] = digest(index)
    pack = _aps(rows, metrics)
    pack["receipt"] = np.array(json.dumps(receipt, sort_keys=True, allow_nan=False))
    for i, row in enumerate(rows):
        pack.update({f"{i:03d}_"+k: v for k, v in row.items()})
    path = directory / (name+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f, **pack)
        f.flush()
        os.fsync(f.fileno())
    inventory = dict(receipt=receipt, images=index, archive=relative_receipt(directory, path),
                     detections=sum(r["detections"] for r in index))
    write_json_exclusive(directory/(name+".json"), inventory)
    fsync_directory(directory)

def _verify_payload(path, receipt, metrics, index):
    with np.load(path, allow_pickle=False) as pack:
        expected = {"ap_box", "ap_mask", "receipt"} | {f"{i:03d}_"+k for i in range(154) for k in FIELDS}
        require(len(pack.files) == len(expected) and set(pack.files) == expected
                and json.loads(str(pack["receipt"])) == receipt, "Incomplete prediction archive")
        rows = [{k: pack[f"{i:03d}_"+k] for k in FIELDS} for i in range(154)]
        require(_index(rows, deep=True) == index, "Per-image hashes or counts differ")
        for k, ap in _aps(rows, metrics).items():
            require(np.array_equal(pack[k], ap), "Stored AP matrix differs")


def verify_epoch(arm_root, epoch, *, deep=True):
    """Verify a single boundary, including both roles and all per-image records. No model execution."""
    root = Path(arm_root).absolute()
    directory = root/"predictions"
    require(type(epoch) is int and epoch in EPOCHS and not {"test", "testing"}.intersection(
        x.casefold() for x in root.parts) and root.resolve(strict=True) == root
        and directory.resolve(strict=True) == directory and (root/"val").resolve(strict=True) == root/"val",
        "Unexpected epoch or arm root")
    marker = json.loads(owned_file(root/"val", f"epoch_{epoch:03d}.json").read_bytes())
    require(marker["split"] == "VAL" and marker["epoch"] == epoch, "VAL boundary mismatch")
    roles = {}
    for role in ROLES:
        name = f"{epoch:03d}_{role}"
        inventory = owned_file(directory, name+".json")
        sidecar = json.loads(inventory.read_bytes())
        index = sidecar["images"]
        expected, metrics = _identity(root, epoch, role)
        expected["image_index_sha256"] = digest(index)
        path = owned_file(directory, name+".npz")
        ref = relative_receipt(directory, path)
        require(len(index) == len({x["image_id"] for x in index}) == 154 and sum(x["gt"] for x in index) == 296
                and [x["index"] for x in index] == list(range(154)) and sidecar["receipt"] == expected
                and sum(x["detections"] for x in index) == sidecar["detections"] and sidecar["archive"] == ref
                and expected["checkpoint_sha256"] == marker["checkpoint_sha256"]
                and expected["formal_standard_val_receipt_sha256"] == marker["jobs"][role+"_STANDARD"]["sha256"],
                "Checkpoint, receipt, archive or VAL identity differs")
        if deep:
            _verify_payload(path, expected, metrics, index)
        roles[role] = dict(npz=ref, receipt=relative_receipt(directory, inventory), images=len(index),
                           detections=sidecar["detections"], image_index_sha256=digest(index))
    npz = sum(x["npz"]["bytes"] for x in roles.values())
    receipts = sum(x["receipt"]["bytes"] for x in roles.values())
    return dict(epoch=epoch, roles=roles, bytes=npz+receipts, npz_bytes=npz, receipt_bytes=receipts,
                checkpoint_sha256=marker["checkpoint_sha256"], deep=deep, status="PASS")


class Validation(Phase5Validation):
    """Preserve Phase5Validation call signatures, four jobs and endpoint evaluation."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        directory = self.arm_root/"predictions"
        directory.mkdir(exist_ok=True)
        require(directory.resolve(strict=True) == directory, "Prediction directory escaped arm root")
        fsync_directory(self.arm_root)
        self._pending = None
        self.prediction_usage = {}

    def _run_pass(self, adapter, epoch, role, mode, *, view=DENSE):
        if mode != "STANDARD" or view != DENSE:
            return super()._run_pass(adapter, epoch, role, mode, view=view)
        require(self._pending is None and role in ROLES and epoch in EPOCHS, "Prediction capture not empty")
        rows = []
        with patch.object(native, "make_observed_validator", _factory(native.make_observed_validator, rows)):
            result = super()._run_pass(adapter, epoch, role, mode, view=view)
        self._pending = (epoch, role, rows)
        return result

    def _publish(self, path, payload):
        # Publish the native document exactly as before. Only a completed dense STANDARD job has pending rows.
        super()._publish(path, payload)
        if self._pending is not None:
            epoch, role, rows = self._pending
            require(path == self.output / f"validation_{epoch:03d}_{role}_STANDARD.json",
                    "Pending observations do not belong to this job")
            _archive(self.arm_root, epoch, role, rows)
            self._pending = None

    def run_epoch(self, adapter, *, epoch, checkpoint_path, role_state_sha256):
        jobs = super().run_epoch(adapter, epoch=epoch, checkpoint_path=checkpoint_path,
                                 role_state_sha256=role_state_sha256)
        require(self._pending is None, "Unpublished predictions")
        # Original capture already validated native matches and replayed the AP. Deep verification is offline.
        self.prediction_usage[epoch] = verify_epoch(self.arm_root, epoch, deep=False)
        return jobs

