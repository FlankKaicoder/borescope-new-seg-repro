"""Exact E200 MASTER extraction and hash-bound TRAIN/VAL image loading."""

from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.exp17.engineering.model import _native_activation_scope
from tools.exp18.checkpoint import state_hash
from tools.exp18.common import require, sha256
from tools.exp18.data import CLASSES
from tools.exp18.model import TRAINING_ONLY_PREFIXES
from tools.pcss_v04.geometry_audit import FRAME, TRAIN_FILE, TRAIN_SHA, letterbox
from tools.pcss_v04.train_model import DECODER_PREFIX

LAYERS = ("p2", "p3", "proto_cv2")
BASE = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(Path(path).read_bytes())


def letterbox_rgb(rgb):
    h, w = rgb.shape[:2]
    rw, rh, left, top, sx, sy = letterbox(w, h)
    canvas = np.full((FRAME, FRAME, 3), 114, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return canvas, (sx, sy, left, top)


def bound_member(root, relative, expected_parts, expected_sha):
    relative = Path(relative)
    require(relative.parts[:2] == expected_parts and len(relative.parts) == 3,
            "Frozen split member is outside its declared directory")
    path = root / relative
    require(path.resolve(strict=True) == path and sha256(path) == expected_sha,
            f"Frozen split member identity differs: {relative}")
    return path


def parse_polygons(label):
    polygons = []
    for line in label.read_text(encoding="utf-8").splitlines():
        items = line.split()
        require(len(items) >= 7 and len(items) % 2 == 1, "Frozen non-polygon label")
        cls = int(items[0])
        points = np.asarray(items[1:], dtype=np.float32).reshape(-1, 2)
        require(0 <= cls < len(CLASSES) and np.isfinite(points).all() and
                ((points >= 0) & (points <= 1)).all(), "Invalid frozen polygon")
        polygons.append((cls, points))
    require(polygons, "No Polygon in a frozen instance-segmentation image")
    return polygons


def load_samples(config, split):
    """Read only the frozen members of the requested diagnostic split."""
    require(split in ("train", "val"), "Only TRAIN and VAL are defined for Phase 1")
    if split == "train":
        index = Path(config["train_metadata"]) / TRAIN_FILE
        root = Path(config["train_root"]).resolve(strict=True)
        require(sha256(index) == TRAIN_SHA, "TRAIN identity manifest changed")
        rows = read_json(index)["sources"]
        require(all(row["split"] == "train" for row in rows), "TRAIN index split differs")
        manifest = [
            ((row["native_image_relative"], row["a_sha256"]),
             (row["native_label_relative"], row["label_sha256"]),
             row["source_size"], str(row["source_id"]), row["native_labels"])
            for row in rows
        ]
        subdir, expected = "base", (668, 1266)
    else:
        val = read_json(BASE / "configs/exp18/formal_h200/protocol.json")["VAL"]["val_metadata"]
        index = Path(val["val_metadata_path"])
        root = Path(val["val_config"]["path"]).resolve(strict=True)
        require(sha256(index) == val["val_files_sha256"], "VAL identity manifest changed")
        manifest = [
            ((row["image"]["path"], row["image"]["sha256"]),
             (row["label"]["path"], row["label"]["sha256"]), row["dimensions"],
             Path(row["image"]["path"]).stem, None)
            for row in read_json(index)["entries"]
        ]
        subdir, expected = "val", (154, 296)

    samples = []
    for image_item, label_item, dim, identity, train_polygons in manifest:
        image = bound_member(root, image_item[0], ("images", subdir), image_item[1])
        label = bound_member(root, label_item[0], ("labels", subdir), label_item[1])
        if train_polygons is not None:
            require(label.read_text(encoding="utf-8").splitlines() ==
                    [record["native_label_line"] for record in train_polygons],
                    f"TRAIN polygons differ from the frozen identity: {identity}")
        samples.append({"image": image, "image_sha256": image_item[1], "dimensions": tuple(dim),
                        "polygons": parse_polygons(label), "id": identity})
    require((len(samples), sum(len(x["polygons"]) for x in samples)) == expected and
            len({x["id"] for x in samples}) == expected[0], f"{split} population differs")
    return samples


def route_inputs(index, module):
    src = module.f if isinstance(module.f, (list, tuple)) else [module.f]
    return [s + index if s < 0 else s for s in src]


class FrozenFeatures:
    """Find P2, the mask head's Neck P3, and the internal Proto.cv2 output."""

    def __init__(self, checkpoint, device="cuda:0"):
        from ultralytics.nn.tasks import SegmentationModel

        require(checkpoint["status"] == "available" and checkpoint["epoch"] == 200,
                "An exact E200 MASTER is required")
        path = Path(checkpoint["path"])
        require(sha256(path) == checkpoint["sha256"], "Checkpoint file SHA256 differs")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload["state"]
        full_sha = state_hash(state)
        require(full_sha == checkpoint["master_state_sha256"], "MASTER state SHA256 differs")
        step = payload.get("step", payload.get("position", {}).get("global_update"))
        require(step == 4200, "E200 logical update differs")
        native = {k: v for k, v in state.items()
                  if not k.startswith((*TRAINING_ONLY_PREFIXES, DECODER_PREFIX))}
        cfg, names = payload["model_config"], payload["class_names"]
        require([names[i] for i in range(len(CLASSES))] == list(CLASSES) and
                all(not v.is_floating_point() or (v.dtype == torch.float32 and bool(torch.isfinite(v).all()))
                    for v in native.values()), "Native MASTER state dtype, values or class map differs")
        with torch.random.fork_rng(devices=[]), _native_activation_scope():
            self.model = SegmentationModel(deepcopy(cfg), ch=3, nc=len(CLASSES), verbose=False)
        self.model.load_state_dict(native, strict=True)
        self.model.names = deepcopy(names)
        self.device = torch.device(device)
        self.model.to(self.device).eval().requires_grad_(False)
        self.before = self._state()
        require(self.before["native_state_sha256"] == state_hash(native), "Native MASTER reload differs")
        self.before["master_state_sha256"] = full_sha
        self.before["checkpoint_sha256"] = checkpoint["sha256"]
        self.modules, self.layers = self._discover(len(cfg["backbone"]))

    def _state(self):
        state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        buffers = {}
        for prefix, module in self.model.named_modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                buffers.update({f"{prefix}.{name}": value.detach().cpu()
                                for name, value in module.named_buffers(recurse=False)})
        return {"native_state_sha256": state_hash(state), "bn_buffer_sha256": state_hash(buffers),
                "bn_buffers": len(buffers)}

    def assert_unchanged(self):
        after = self._state()
        require(all(self.before[k] == value for k, value in after.items()) and
                all(not m.training for m in self.model.modules()) and
                all(not p.requires_grad and p.grad is None for p in self.model.parameters()),
                "Frozen native model or BN changed during diagnostics")
        return {"before": self.before, "after": after, "unchanged": True}

    @torch.inference_mode()
    def _discover(self, backbone_size):
        blocks = list(self.model.model)
        segment_index = len(blocks) - 1
        segment = blocks[segment_index]
        proto = segment.proto
        shape = {}

        def capture(key):
            def hook(_module, _inputs, output):
                if isinstance(output, torch.Tensor) and output.ndim == 4:
                    shape[key] = list(output.shape[1:])
            return hook

        with ExitStack() as stack:
            for i, module in enumerate(blocks):
                stack.callback(module.register_forward_hook(capture(i)).remove)
            for name, module in (("cv1", proto.cv1), ("upsample", proto.upsample), ("cv2", proto.cv2)):
                stack.callback(module.register_forward_hook(capture(name)).remove)
            self.model(torch.zeros(1, 3, FRAME, FRAME, device=self.device))

        def stride(key):
            _, h, w = shape[key]
            require(h == w and FRAME % h == 0, "Feature grid shape differs")
            return FRAME // h

        p2 = max(i for i in range(backbone_size) if stride(i) == 4)
        seg_inputs = route_inputs(segment_index, segment)
        p3 = seg_inputs[0]
        require(p2 in route_inputs(p2 + 1, blocks[p2 + 1]) and stride(p2 + 1) == 8 and
                p3 >= backbone_size and stride(p3) == 8 and stride("cv1") == stride(p3) and
                stride("upsample") == stride("cv2") == 4, "Observed P2/P3/Proto graph differs")

        def row(key, module, path, upstream, downstream):
            return {"path": path, "type": type(module).__name__, "stride": stride(key),
                    "channels": shape[key][0], "feature_hw": shape[key][1:],
                    "upstream": upstream, "downstream": downstream}

        def top(i):
            return row(i, blocks[i], f"model.{i}", route_inputs(i, blocks[i]),
                       [j for j in range(i + 1, len(blocks)) if i in route_inputs(j, blocks[j])])

        meta = {"p2": top(p2), "p3": top(p3), "proto_cv2": row(
            "cv2", proto.cv2, f"model.{segment_index}.proto.cv2",
            [f"model.{segment_index}.proto.upsample"],
            [f"model.{segment_index}.proto.cv3"])}
        meta["p3"]["prototype_route"] = [f"model.{segment_index}.proto.{k}" for k in ("cv1", "upsample", "cv2")]
        return {"p2": blocks[p2], "p3": blocks[p3], "proto_cv2": proto.cv2}, meta

    @torch.inference_mode()
    def __call__(self, batch):
        require(batch.ndim == 4 and batch.shape[1:] == (3, FRAME, FRAME) and
                batch.dtype == torch.float32 and batch.device == self.device, "Feature input contract differs")
        features = {}

        def capture(name):
            def hook(_module, _inputs, output):
                features[name] = output
            return hook

        with ExitStack() as stack:
            for name, module in self.modules.items():
                stack.callback(module.register_forward_hook(capture(name)).remove)
            self.model(batch)
        require(set(features) == set(LAYERS) and all(bool(torch.isfinite(x).all()) for x in features.values()),
                "Missing or nonfinite frozen activations")
        return features
