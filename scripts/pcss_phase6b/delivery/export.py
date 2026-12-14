"""CPU-only delivery of one explicitly pinned, selected Phase 6 MASTER Best."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.formal_preflight import VAL_FILES_SHA
from tools.pcss_phase5 import export as old
from tools.pcss_phase5.eval import EVALUATOR_SHA256, endpoint_selection
from tools.pcss_v04 import pilot_report as pilot, pilot_run as io

BASE = Path("/root/p6final_20261214")
VAL = Path("/root/autodl-tmp/exp15_jd_val_seed42_20261115/evaluation")
YAML_SHA = "e1220bd9b22867f6e77fc001ca304ae4097b9881b49973a232495fb6619be6c5"
LIMITS = dict(atol=.001, rtol=.001, box_max_px=.1, confidence_max=.001, effective_mask_iou_min=.99)
ARMS = ("j0", "j1", "pcss")


def local(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and path.stat().st_nlink == 1, "Expected unaliased regular input")
    return path


def read(path, pin=None):
    raw = local(path).read_bytes()
    require(pin is None or hash_bytes(raw).hexdigest() == pin, "File identity mismatch")
    return json.loads(raw)


def selected(root, args):
    done = read(root/"DONE.json", args.done_sha)
    require(pilot.is_sha(done["start_sha256"]), "Missing START digest")
    start = read(root/"START.json", done["start_sha256"])
    policy = read(root/"POLICY.json")
    claim = read(root.parents[1]/"CLAIM.json")
    b, cfg = start["bindings"], policy["config"]
    require(done["status"] == "TRAIN_COMPLETE" and done["stage"] == start["stage"] == b["stage"] == "formal"
            and done["arm"] == start["arm"] == b["arm_id"] == policy["arm"] == claim["arm"] == args.arm
            and policy["task"] == b["execution_id"] == claim["task"] == args.task
            and done["seed"] == start["seed"] == cfg["seed"] == b["seed"] == claim["seed"] in (42, 142)
            and done["policy_sha256"] == digest(policy) == b["approval_sha256"] == claim["policy_sha256"]
            and b["source_sha256"] == digest(policy["implementation"])
            and b["code_commit"] == start["code_commit"] == policy["code_commit"]
            and b["config_sha256"] == start["config_sha256"] == digest(cfg)
            and start["recipe"] == cfg["recipe"] in ("A0", "S") and cfg["test_authorized"] is False
            and b["prediction_view"] == cfg["primary_view"] == old.DENSE and policy["schedule"] == "H200"
            and start["evaluator_sha256"] == EVALUATOR_SHA256
            and done["effective_updates"] == 4200 and done["val_passes"] == 160
            and done["TEST"] == done["amp_skips"] == 0 and sha256(local(root/"steps.jsonl")) == done["steps_sha256"],
            "Unverified formal endpoint")
    epochs = pilot.read_jsonl(local(root/"epochs.jsonl"), done["epochs_sha256"])
    require(len(epochs) == 200, "Incomplete H200")
    jobs = {}
    for e, row in enumerate(epochs, 1):
        require(row["epoch"] == e and row["step"] == 21*e, "Epoch clock")
        if e % 5:
            require("val" not in row and "checkpoint" not in row, "Unexpected validation boundary")
            continue
        ck = row["checkpoint"]
        pilot.validate_checkpoint(ck, root, epoch=e, verify_binary=False)
        require(ck["file"] == f"checkpoints/E{e:03}.pt" and set(row["val"]) == set(pilot.JOBS)
                and ck["policy_sha256"] == start["e0_checkpoint"]["policy_sha256"]
                and read(root/"val"/f"epoch_{e:03}.json") == dict(epoch=e, checkpoint_sha256=ck["sha256"],
                        split="VAL", jobs=row["val"]), "Validation boundary")
        jobs[e] = {}
        for job, ref in row["val"].items():
            name = f"{e:03}_{job}.json"
            path = local(root/"val"/("validation_"+name))
            require(ref["file"] == "val/"+path.name and path.stat().st_size == ref["bytes"]
                    and pilot.is_sha(ref["sha256"]), "Validation receipt")
            doc = read(path, ref["sha256"])
            require(doc["binding"] == read(root/"val"/("begin_"+name))
                    and doc["binding"]["val_files_sha256"] == VAL_FILES_SHA
                    and doc["binding"]["evaluator_sha256"] == EVALUATOR_SHA256, "Frozen VAL binding")
            jobs[e][job] = dict(reference=ref, metrics=pilot.validate_val(doc, ck, e, job, b))
    pilot.validate_endpoint(done["endpoint"], jobs, epochs)
    ck, ref = endpoint_selection(done["endpoint"], "MASTER", "BEST")
    require(ck["sha256"] == args.checkpoint_sha and local(root/ck["file"]).parent == root/"checkpoints"
            and read((root/ck["file"]).with_suffix(".receipt.json")) == ck, "Pinned MASTER Best differs")
    pilot.validate_checkpoint(ck, root, epoch=ck["epoch"], verify_binary=True)
    route = cfg["prefix"]
    identity = dict(task=args.task, arm=args.arm, seed=b["seed"], recipe=cfg["recipe"],
                    architecture=policy["architecture"], prefix_sha256=route["sha256"] if route else None,
                    done_sha256=args.done_sha, policy_sha256=b["approval_sha256"], code_commit=b["code_commit"],
                    val_receipt_sha256=ref["sha256"], evaluator_sha256=EVALUATOR_SHA256, val_jobs=160,
                    epoch=ck["epoch"], role="MASTER", selection="BEST", prediction_view=old.DENSE,
                    checkpoint_sha256=ck["sha256"], role_state_sha256=ck["role_state_sha256"]["MASTER"])
    return b, ck, identity


def model(root, bindings, ck, identity):
    from tools.pcss_phase5 import model as p5, runtime
    if identity["architecture"] == "yolo26n-seg":
        require("objective" not in bindings and "architecture" not in bindings, "Dual policy")
        context, select = nullcontext(), old.select_prediction_view
    else:
        from scripts.pcss_phase6b.dense import adapter
        require(identity["architecture"] == bindings["architecture"] == adapter.ARCH
                and bindings["objective"] == adapter.OBJECTIVE, "Unsupported architecture")
        context, select = adapter.installed(), adapter.select
    with context:
        payload = runtime.read_checkpoint(root, bindings, ck)
        counts = [sum(k.startswith(p) for k in payload["state"]) for p in old.TRAINING_ONLY]
        require(counts == {"j0": [0, 0], "j1": [4, 0], "pcss": [4, 4]}[identity["arm"]], "Auxiliary state")
        del payload
        graph, _, state = old.native_role(root, ck, "MASTER")
        # The R3 helper predates explicit task metadata on the reconstructed module.
        graph.task = "segment"
        if identity["architecture"] == "yolo26n-seg":
            p5._validate_topology(graph)
        require(state["training_only_tensor_count_omitted"] == sum(counts), "Unexpected omitted tensors")
        state["runtime_sha256"] = sha256(runtime.__file__)
        state["projection_and_decoder_counts"] = counts
        return select(graph, old.DENSE).fuse(verbose=False), state


def export_graph(reference, sample, target):
    import onnx
    import torch
    from onnx import TensorProto as tp

    graph = deepcopy(reference)
    head = graph.model[-1]
    require(not head.end2end and not graph.end2end and head.max_det == 300, "Incorrect prediction view")
    head.export, head.format, head.dynamic = True, "onnx", False
    source = BytesIO()
    with torch.inference_mode():
        tensor = torch.from_numpy(sample)
        graph(tensor)
        torch.onnx.export(graph, tensor, source, dynamo=False, opset_version=17, do_constant_folding=True,
                          input_names=["images"], output_names=["output0", "output1"])
    net = onnx.load_model_from_string(source.getvalue())
    metadata = dict(task="segment", end2end="False", imgsz="[640, 640]", stride="32", batch="1", channels="3",
                    names=str(dict(enumerate(pilot.CLASSES))), args="{'nms': False}", quantize="None")
    onnx.helper.set_model_props(net, metadata)
    require([(x.domain, x.version) for x in net.opset_import] == [("", 17)] and
            all(x.type.tensor_type.elem_type == tp.FLOAT for x in net.graph.output), "Expected FP32 opset 17")
    names = [x.name for x in net.graph.initializer]
    for node in net.graph.node:
        names.extend((node.name, *node.input, *node.output))
    require(not any(word in name.lower() for name in names
                    for word in ("one2one", "semseg", "region_projection", "pcss_decoder")), "Training head in graph")
    operators = Counter(node.op_type for node in net.graph.node)
    require(not set(operators).intersection({"RoiAlign", "NonMaxSuppression", "QuantizeLinear", "DequantizeLinear"})
            and all(not n.domain for n in net.graph.node), "Embedded postprocess or nonstandard operator")
    allowed = {tp.FLOAT, tp.INT64, tp.INT32, tp.BOOL}
    tensors = [*net.graph.initializer, *(a.t for n in net.graph.node for a in n.attribute if a.HasField("t"))]
    require(all(t.data_type in allowed and not t.external_data for t in tensors)
            and all(a.i in allowed for n in net.graph.node if n.op_type == "Cast" for a in n.attribute if a.name == "to"),
            "Mixed precision, quantized or external tensor")
    data = net.SerializeToString()
    with target.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    pin = hash_bytes(data).hexdigest()
    require(sha256(local(target)) == pin, "Graph write verification")
    return dict(sha256=pin, bytes=len(data), filename=target.name, operators=dict(operators), opset=17,
                layout=old.validate_onnx(target, old.DENSE), output_dtype="float32")


def tensor_delta(ref, candidate):
    import numpy as np
    require(ref.dtype == candidate.dtype == np.float32 and ref.shape == candidate.shape, "FP32 tensor layout")
    finite = [int(x.size-np.isfinite(x).sum()) for x in (ref, candidate)]
    if any(finite):
        return dict(ok=False, nonfinite=finite)
    delta = np.abs(ref - candidate)
    excess = int(np.count_nonzero(delta > LIMITS["atol"]+LIMITS["rtol"]*np.abs(ref)))
    return dict(ok=excess == 0, outside=excess, max_abs=float(delta.max()), mean_abs=float(delta.mean(dtype=np.float64)))


def post_delta(first, second):
    """No rematching after class-aware NMS. Empty/empty masks do not enter foreground IoU."""
    import numpy as np
    (a, ma), (b, mb) = first, second
    counts, active = [], []
    for det, masks in (first, second):
        require(det.shape == (len(det), 38) and masks.shape == (len(det), 160, 160)
                and np.isfinite(det).all() and np.isin(det[:, 5], np.arange(7)).all()
                and np.all((det[:, 4] > .25) & (det[:, 4] <= 1)), "Invalid NMS layout")
        cls = det[:, 5].astype(int)
        counts.append(np.bincount(cls, minlength=7).tolist())
        active.append(np.bincount(cls[masks.any(axis=(1, 2))], minlength=7).tolist())
    paired = bool(np.array_equal(a[:, 5], b[:, 5]))
    result = dict(torch=counts[0], ort=counts[1], torch_nonempty=active[0], ort_nonempty=active[1],
                  ordered_classes_equal=paired, ok=False)
    if not paired:
        return result
    inter = np.logical_and(ma, mb).sum((1, 2))
    union = np.logical_or(ma, mb).sum((1, 2))
    valid = union > 0
    ratios = inter[valid]/union[valid]
    box = float(np.abs(a[:, :4]-b[:, :4]).max(initial=0))
    score = float(np.abs(a[:, 4]-b[:, 4]).max(initial=0))
    result.update(max_box_px=box, max_conf=score, nonempty_union=int(valid.sum()),
                  empty_both=int((~valid).sum()), min_iou=float(ratios.min()) if ratios.size else None,
                  iou_sum=float(ratios.sum()), union=int(union.sum()), xor=int((union-inter).sum()),
                  unequal_masks=int((union != inter).sum()), below_iou=int((ratios < LIMITS["effective_mask_iou_min"]).sum()))
    result["ok"] = (active[0] == active[1] and result["below_iou"] == 0
                    and box <= LIMITS["box_max_px"] and score <= LIMITS["confidence_max"])
    return result


def compare(reference, session, sample):
    import torch
    with torch.inference_mode():
        torch_out, _ = reference(torch.from_numpy(sample))
        native = tuple(x.cpu().numpy() for x in torch_out)
        exported = tuple(session.run(["output0", "output1"], {"images": sample}))
        require(tuple(x.shape for x in native) == old.OUTPUT_SHAPES[old.DENSE], "Dense output layout")
        raw = [tensor_delta(a, b) for a, b in zip(native, exported, strict=True)]
        if any("nonfinite" in x for x in raw):
            return dict(ok=False, raw=raw, post=None)
        post = post_delta(*(old._prediction_view(x, old.DENSE, .25) for x in (native, exported)))
        return dict(ok=all(x["ok"] for x in raw) and post["ok"], raw=raw, post=post)


def summary(rows):
    posts = [x["post"] for x in rows if x["post"] is not None]
    matched = [p for p in posts if p["ordered_classes_equal"]]
    count = sum(x["nonempty_union"] for x in matched)
    union = sum(x["union"] for x in matched)
    xor = sum(x["xor"] for x in matched)
    totals = {key: [sum(p[key][i] for p in posts) for i in range(7)]
              for key in ("torch", "ort", "torch_nonempty", "ort_nonempty")}
    raw = [[row["raw"][n] for row in rows] for n in (0, 1)]
    return dict(ok=len(rows) == 154 and count > 0 and all(x["ok"] for x in rows), images=len(rows),
                raw=[dict(failed_images=sum(not r["ok"] for r in tensor),
                          max_abs=max((r["max_abs"] for r in tensor if "max_abs" in r), default=None),
                          outside_finite_elements=sum(r.get("outside", 0) for r in tensor)) for tensor in raw],
                failed_images=sum(not r["ok"] for r in rows), post_checked=len(posts),
                post_failed_images=sum(not p["ok"] for p in posts), classes=list(pilot.CLASSES),
                counts=totals, unpaired_images=len(posts)-len(matched),
                max_box_px=max((p["max_box_px"] for p in matched), default=None),
                max_conf=max((p["max_conf"] for p in matched), default=None),
                effective_pairs=count, empty_both=sum(p["empty_both"] for p in matched),
                unequal_masks=sum(p["unequal_masks"] for p in matched),
                below_iou=sum(p["below_iou"] for p in matched), xor=xor, union=union,
                mean_iou=sum(p["iou_sum"] for p in matched)/count if count else None,
                min_iou=min((p["min_iou"] for p in matched if p["min_iou"] is not None), default=None),
                global_iou=(union-xor)/union if union else None)


class DeliveryIO(io.PilotIO):
    """Allow formal receipt reads, then only the two metadata files and current verified image."""
    def __init__(self, out, frozen, owned):
        super().__init__(out, frozen)
        self.current = None
        self.archive = owned/"val"
        self.receipts = {self.archive/f"epoch_{e:03}.json" for e in range(5, 201, 5)}
        self.receipts.update(self.archive/f"{kind}_{e:03}_{job}.json" for e in range(5, 201, 5)
                             for kind in ("begin", "validation") for job in pilot.JOBS)

    def _read(self, value):
        if isinstance(value, (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(value))
            full = path.resolve()
            if full.is_relative_to(VAL):
                require(self.validating and path == full and (full == self.current or full in self.val_metadata),
                        "Outside the fixed VAL image allowlist")
            if full.is_relative_to(self.archive):
                require(path == full and full in self.receipts, "Unscheduled validation receipt")
                self.cpu.check_read(path)
                return
        super()._read(value)


def val_inputs(guard, frozen):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox

    require(guard.validating and read(VAL/"val_only.yaml", YAML_SHA) == frozen["val_metadata"]["val_config"],
            "VAL configuration changed")
    entries = read(VAL/"val_files.json", VAL_FILES_SHA)["entries"]
    require(len(entries) == 154, "VAL population")
    pad = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True, stride=32)
    visited = set()
    for entry in entries:
        member = entry["image"]
        rel = Path(member["path"])
        require(rel.parts[:2] == ("images", "val") and len(rel.parts) == 3 and rel.name not in (".", "..")
                and pilot.is_sha(member["sha256"]), "Invalid pinned VAL image")
        image_id = hash_bytes(rel.stem.encode("utf-8")).hexdigest()
        require(image_id not in visited, "Duplicate VAL image")
        visited.add(image_id)
        guard.current = guard.val_root/rel
        try:
            data = local(guard.current).read_bytes()
        finally:
            guard.current = None
        require(hash_bytes(data).hexdigest() == member["sha256"], "VAL image bytes differ")
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        require(pixels is not None and list(pixels.shape[1::-1]) == entry["dimensions"], "VAL image dimensions")
        rgb = pad(image=pixels)[:, :, ::-1]
        sample = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)/255.
        require(sample.shape == old.INPUT_SHAPE and sample.dtype == np.float32, "VAL input format")
        yield image_id, sample


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("Offline delivery only")


def run(args):
    require(re.fullmatch("T0[1-8]", args.task) and args.arm in ARMS
            and pilot.is_sha(args.done_sha) and pilot.is_sha(args.checkpoint_sha), "Missing identity pins")
    out = args.out
    root = BASE/args.task/"formal"/args.arm
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.dont_write_bytecode and
            out.parent == BASE and re.fullmatch("export_[a-zA-Z0-9_-]{1,64}", out.name)
            and root.resolve(strict=True) == root and root.is_dir() and not out.is_symlink(), "CPU-only owner scope")
    out.mkdir(exist_ok=False)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", PIP_NO_INDEX="1",
                      GIT_OPTIONAL_LOCKS="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    scratch = io.set_scratch(out)
    os.chdir(scratch/"tmp")
    sys.addaudithook(offline)
    versions = old.require_export_environment()
    require(versions["onnx"] == "1.18.0" and versions["onnxruntime"] == "1.22.1", "B06 isolated toolchain required")
    import cv2
    import onnxruntime as ort
    import torch
    import torchvision
    from tools.pcss_phase5.run import profile, approved_val
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    versions.update(opencv=cv2.__version__, torchvision=torchvision.__version__)
    val_root = VAL/"frozen_val"
    require(val_root.resolve(strict=True) == val_root and val_root.is_dir(), "Canonical frozen VAL root")
    frozen, evaluator = approved_val(profile())
    meta = frozen["val_metadata"]
    require(digest(evaluator) == EVALUATOR_SHA256 and meta["val_files_sha256"] == VAL_FILES_SHA
            and meta["val_config_sha256"] == YAML_SHA and Path(meta["val_config"]["path"]) == VAL/"frozen_val"
            and Path(meta["val_metadata_path"]) == VAL/"val_files.json"
            and Path(meta["val_config_path"]) == VAL/"val_only.yaml" and VAL.resolve(strict=True) == VAL,
            "Unrecognized validation source")
    guard = DeliveryIO(out, frozen, root)
    with guard.scope():
        bindings, ck, source = selected(root, args)
        reference, state = model(root, bindings, ck, source)
        sample, identity = old._inputs(None)
        target = out/"model.onnx"
        graph = export_graph(reference, sample, target)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
        session = ort.InferenceSession(str(target), sess_options=opts, providers=["CPUExecutionProvider"])
        require(session.get_providers() == ["CPUExecutionProvider"], "Unexpected inference backend")
        random = compare(reference, session, sample)
        rows = []
        with guard.val_reads():
            for image_id, image in val_inputs(guard, frozen):
                rows.append(dict(image_id=image_id, rgb_nchw_sha256=hash_bytes(image.tobytes()).hexdigest(),
                                 **compare(reference, session, image)))
                if len(rows) % 25 == 0:
                    print("CPU_PARITY", len(rows), flush=True)
        checks = summary(rows)
        require(not torch.cuda.is_initialized() and not any(guard.cpu.events.values())
                and not any(guard.train.events.values()) and sha256(local(target)) == graph["sha256"]
                and selected(root, args) == (bindings, ck, source), "Source, CPU or output integrity")
        detail = write_json_exclusive(out/"PARITY.json", rows)
        report = dict(schema="PHASE6_MASTER_BEST_CPU_ONNX_V1", status="PASS" if random["ok"] and checks["ok"] else "HOLD",
                      source=source, state=state, versions=versions, graph=graph, device="cpu", threads=2,
                      providers=session.get_providers(), thresholds=LIMITS, synthetic=dict(input=identity, **random),
                      val_files_sha256=VAL_FILES_SHA, val_config_sha256=YAML_SHA, val=checks,
                      postprocess=dict(conf=.25, iou=.70, max_det=300, multi_label=True, agnostic=False,
                                       mask_shape=[160, 160], upsample=False, pairing="NMS order"),
                      input="centered 640x640 LetterBox, RGB NCHW FP32 /255", parity_sha256=detail["sha256"],
                      implementation_sha256=sha256(Path(__file__)), phase5_export_sha256=sha256(old.__file__),
                      cpu_guard=guard.cpu.events, train_guard=guard.train.events,
                      training=False, labels_read=0, TEST=0, board=False)
        receipt = write_json_exclusive(out/"REPORT.json", report)
        print(report["status"], receipt["sha256"], graph["sha256"], flush=True)
        return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", required=True, choices=[f"T0{i}" for i in range(1, 9)])
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--done-sha", required=True)
    parser.add_argument("--checkpoint-sha", required=True)
    parser.add_argument("--out", required=True, type=Path)
    raise SystemExit(run(parser.parse_args()))
