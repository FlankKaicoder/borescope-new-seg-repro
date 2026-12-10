"""Export one authenticated Phase 5 role to fixed-shape ONNX and audit CPU parity."""
import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_v04 import pilot_report as pilot
from .eval import DENSE, END_TO_END, select_prediction_view


INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPES = {DENSE: ((1, 43, 8400), (1, 32, 160, 160)),
                 END_TO_END: ((1, 300, 38), (1, 32, 160, 160))}
SCHEMA = "PCSS_PHASE5_FULL_CHECKPOINT_V1"
TRAINING_ONLY = ("region_projection.", "pcss_decoder.")


def require_export_environment():
    """Inspect local dependencies so the script never bootstraps the toolchain."""
    expected = ("ultralytics", "torch", "onnx", "onnxruntime", "numpy")
    installed = {}
    for name in expected:
        try:
            installed[name] = version(name)
        except PackageNotFoundError as error:
            raise ValueError(f"Missing dependency in the isolated ONNX environment: {name}") from error
    require(installed["ultralytics"] == "8.4.117", "ONNX exporter must use the pinned Phase 5 Ultralytics")
    return installed


def native_role(arm_root, receipt, role):
    import torch
    from ultralytics.nn.tasks import SegmentationModel
    from tools.exp18.checkpoint import state_hash
    from tools.exp18.data import CLASSES

    artifact = pilot.receipt_path(arm_root, receipt)
    require(artifact.parent == arm_root / "checkpoints" and artifact.suffix == ".pt"
            and role in pilot.ROLES and receipt["epoch"] > 0
            and pilot.read_json(artifact.with_suffix(".receipt.json")) == receipt,
            "ONNX export requires a committed Phase 5 role checkpoint and exact sidecar")
    payload = torch.load(artifact, map_location="cpu", weights_only=True)
    require(payload["schema"] == SCHEMA and payload["role_state_sha256"] == receipt["role_state_sha256"]
            and payload["epoch"] == receipt["epoch"] and payload["step"] == receipt["step"],
            "Authenticated ONNX checkpoint does not match the Phase 5 native training format")
    state = payload["state"] if role == "MASTER" else payload["ema"]["state"]
    require(state_hash(state) == receipt["role_state_sha256"][role] and all(torch.isfinite(t).all() for t in state.values()),
            "ONNX role weights do not reproduce the sealed native state")
    names = payload["class_names"]
    require(tuple(names[i] for i in range(len(CLASSES))) == CLASSES, "ONNX seven-class mapping differs from VAL")
    graph = SegmentationModel(deepcopy(payload["model_config"]), ch=3, nc=len(CLASSES), verbose=False)
    native = {key: value for key, value in state.items() if not key.startswith(TRAINING_ONLY)}
    require(set(native) == set(graph.state_dict()), "Unrecognized training-only state or incomplete native inference tensors")
    graph.load_state_dict(native, strict=True)
    graph.names = names
    graph.task = "segment"
    graph.requires_grad_(False).eval().float()
    return graph, artifact, {"native_export_state_sha256": state_hash(native),
                             "training_only_tensor_count_omitted": len(state) - len(native)}


def validate_onnx(path, view):
    import onnx

    model = onnx.load(path)
    onnx.checker.check_model(model)

    def dims(value):
        return tuple(d.dim_value for d in value.type.tensor_type.shape.dim)

    require(len(model.graph.input) == 1 and model.graph.input[0].name == "images"
            and dims(model.graph.input[0]) == INPUT_SHAPE
            and model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT,
            "ONNX input shape, count or element type differs")
    shapes = tuple(dims(output) for output in model.graph.output)
    require(tuple(output.name for output in model.graph.output) == ("output0", "output1")
            and shapes == OUTPUT_SHAPES[view], f"Unexpected Phase 5 ONNX output layout: {shapes}")
    metadata = {p.key: p.value for p in model.metadata_props}
    require(metadata.get("task") == "segment" and metadata.get("end2end") == str(view == END_TO_END)
            and all(not any(token in item.name for token in (*TRAINING_ONLY, ".semseg.")) for item in model.graph.initializer),
            "ONNX metadata or exported training-only structure differs")
    return {"inputs": [{"name": "images", "shape": INPUT_SHAPE, "dtype": "float32"}],
            "outputs": [{"name": out.name, "shape": dims(out)} for out in model.graph.output], "metadata": metadata}


def _inputs(sample_path):
    import numpy as np

    if sample_path is None:
        pixels = np.random.default_rng(42).integers(0, 256, INPUT_SHAPE, dtype=np.uint8)
        sample = pixels.astype(np.float32) / 255.
        kind = "synthetic_wiring_only"
    else:
        sample = np.load(sample_path, allow_pickle=False)
        kind = "caller_supplied_preprocessed"
    require(sample.shape == INPUT_SHAPE and sample.dtype == np.float32 and np.isfinite(sample).all()
            and 0. <= sample.min() <= sample.max() <= 1., "Expected one normalized RGB NCHW FP32 input")
    contiguous = np.ascontiguousarray(sample)
    return contiguous, {"kind": kind, "rgb_nchw_fp32_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest()}


def _prediction_view(raw, view, threshold):
    import torch
    from ultralytics.utils import nms, ops

    pred, proto = (torch.from_numpy(t).float() for t in raw)
    detections, = nms.non_max_suppression(pred.clone(), threshold, .70, nc=7, max_det=300,
                                          multi_label=True, agnostic=False, end2end=view == END_TO_END)
    masks = ops.process_mask(proto[0], detections[:, 6:], detections[:, :4], INPUT_SHAPE[-2:])
    return detections.numpy(), masks.numpy()


def parity(graph, path, view, sample, *, atol, rtol):
    import numpy as np
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    backend = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    reference = select_prediction_view(deepcopy(graph).eval(), view).fuse()
    torch.set_num_threads(2)
    with torch.inference_mode():
        torch_out, _ = reference(torch.from_numpy(sample))
    native = tuple(array.cpu().numpy() for array in torch_out)
    exported = tuple(backend.run(["output0", "output1"], {"images": sample}))
    tensor_results = []
    for index, (ref, candidate, shape) in enumerate(zip(native, exported, OUTPUT_SHAPES[view], strict=True)):
        require(ref.shape == candidate.shape == shape and np.isfinite(ref).all() and np.isfinite(candidate).all(),
                f"Nonfinite tensor or layout difference in output{index}")
        distance = np.abs(ref - candidate)
        tensor_results.append({"name": f"output{index}", "shape": shape, "max_abs_error": float(distance.max()),
                               "mean_abs_error": float(distance.mean()),
                               "allclose": bool(np.allclose(ref, candidate, atol=atol, rtol=rtol))})
    mask_results = []
    for threshold in (.001, .25):
        a, mask_a = _prediction_view(native, view, threshold)
        b, mask_b = _prediction_view(exported, view, threshold)
        same_shape = a.shape == b.shape and mask_a.shape == mask_b.shape
        same_classes = bool(same_shape and np.array_equal(a[:, 5], b[:, 5]))
        counts = {"conf": threshold, "torch_instances": len(a), "onnx_instances": len(b),
                  "ordered_classes_equal": same_classes, "max_box_coordinate_error": None,
                  "labelled_mask_iou_min": None, "identical_binary_masks": None}
        if same_classes and len(a):
            width = np.logical_or(mask_a, mask_b).sum(axis=(1, 2))
            overlap = np.logical_and(mask_a, mask_b).sum(axis=(1, 2))
            iou = np.divide(overlap, width, out=np.ones(len(a)), where=width != 0)
            counts.update(max_box_coordinate_error=float(np.abs(a[:, :4] - b[:, :4]).max()),
                          labelled_mask_iou_min=float(iou.min()), identical_binary_masks=bool(np.array_equal(mask_a, mask_b)))
        mask_results.append(counts)
    return {"provider": backend.get_providers(), "atol": atol, "rtol": rtol, "tensors": tensor_results,
            "fixed_postprocessing_views": mask_results,
            "tensor_parity": all(item["allclose"] for item in tensor_results)}


def export_role(arm_root, receipt, role, output, *, view, sample_path=None, atol=.001, rtol=.001):
    environment = require_export_environment()
    # Prevent the pinned exporter from trying to bootstrap optional dependencies.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics.engine.exporter import Exporter

    graph, checkpoint, state = native_role(arm_root, receipt, role)
    require(view in OUTPUT_SHAPES, "Unsupported Phase 5 ONNX view")
    require(atol > 0 and rtol > 0, "Use explicitly positive engineering parity tolerances")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    graph.pt_path = str(output / "model.pt")
    instance = Exporter(overrides={"format": "onnx", "imgsz": 640, "batch": 1, "device": "cpu",
                        "opset": 17, "simplify": False, "dynamic": False, "nms": False,
                        "end2end": view == END_TO_END, "quantize": None, "max_det": 300, "task": "segment"})
    result = Path(instance(model=select_prediction_view(deepcopy(graph), view)))
    require(result.resolve(strict=True) == output / "model.onnx", "ONNX exporter created an unbound file")
    layout = validate_onnx(result, view)
    sample, identity = _inputs(sample_path)
    comparison = parity(graph, result, view, sample, atol=atol, rtol=rtol)
    require(sha256(checkpoint) == receipt["sha256"], "Export changed the sealed input checkpoint")
    package = {"status": "PASS" if comparison["tensor_parity"] else "HOLD",
               "schema": "PCSS_PHASE5_ONNX_PARITY_V1", "view": view, "role": role, "epoch": receipt["epoch"],
               "checkpoint": receipt, **state, "toolchain": environment, "sample": identity,
               "onnx": {"file": result.name, "sha256": sha256(result), "bytes": result.stat().st_size, **layout},
               "comparison": comparison}
    write_json_exclusive(output / "ONNX_PARITY.json", package)
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--role", choices=pilot.ROLES, required=True)
    parser.add_argument("--view", choices=tuple(OUTPUT_SHAPES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, help="An approved, preprocessed TRAIN-only NPY; omission uses a synthetic input")
    parser.add_argument("--atol", type=float, default=.001)
    parser.add_argument("--rtol", type=float, default=.001)
    args = parser.parse_args()
    result = export_role(args.arm_root.resolve(strict=True), pilot.read_json(args.receipt), args.role, args.output,
                         view=args.view, sample_path=args.sample, atol=args.atol, rtol=args.rtol)
    print(f"{result['status']} {result['onnx']['sha256']} {result['view']} E{result['epoch']}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
