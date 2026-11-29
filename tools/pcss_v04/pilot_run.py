"""Bounded native PCSS pilot worker and serial supervisor."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import warnings

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory, lease

ARMS = ("pilot_a", "pilot_an")
EPOCHS = 50
STEPS_PER_EPOCH = 21
VAL_EPOCHS = tuple(range(5, 51, 5))
VAL_JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
COEFFICIENT = 24.
FROZEN_CLASS_COUNTS = [430, 758, 1400, 1170, 557, 1328]
IDENTITY_KEYS = ("native_batch_sha256", "matching_sha256", "roi_target_sha256", "n_replay_sha256", "trace_sha256")
RESEARCH_BASE = "8b2380f55c072849f3d70b874c0b40942462947f"
HISTORICAL_COMMIT = "41e09feb84f53938ef4a15503167272c7c44e05f"
FROZEN_PROFILE = {
    "schema": "PCSS_V04_PILOT_V1", "base_commit": RESEARCH_BASE, "arms_serial": list(ARMS), "seed": 42,
    "epochs_per_arm": EPOCHS, "schedule_epochs": 200, "batches_per_epoch": STEPS_PER_EPOCH,
    "native_images_per_epoch": 668, "batch_size": 32, "last_batch_size": 28, "imgsz": 640,
    "amp_dtype": "float16", "amp_initial_scale": 1., "optimizer": "AdamW", "clip_global_norm": 10.,
    "supcon": 8., "lambda": COEFFICIENT, "roi_expansion": 1.3, "roi_size": [16, 16],
    "val_epochs": list(VAL_EPOCHS), "val_jobs": list(VAL_JOBS), "test_authorized": False,
    "formal_h200_authorized": False,
}


def now():
    return datetime.now().astimezone().isoformat()


def json_read(path):
    return json.loads(path.read_bytes())


def append_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def verify_file(directory, receipt):
    path = directory / receipt["file"]
    require(path.resolve(strict=True) == path and path.is_relative_to(directory) and path.is_file()
            and path.stat().st_size == receipt["bytes"] and sha256(path) == receipt["sha256"],
            "Pilot checkpoint or metric artifact identity changed")
    return path


def receipt(directory, path):
    return {"file": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


class PilotIO:
    """Forbid TEST, keep assets read-only, and scope asset VAL reads to an active pass."""
    def __init__(self, arm_root, frozen):
        from tools.exp18.guards import CPUExecutionGuard, TrainOnlyGuard

        self.root = arm_root
        self.cpu = CPUExecutionGuard((arm_root,), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
        self.train = TrainOnlyGuard((arm_root,), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
        metadata = frozen["val_metadata"]
        self.val_root = Path(metadata["val_config"]["path"]).resolve()
        self.val_metadata = {Path(metadata[key]).resolve() for key in ("val_config_path", "val_metadata_path")}
        self.val_directories = {self.val_root / kind / "val" for kind in ("images", "labels")}
        self.validating = False
        self.active = False

    @contextmanager
    def scope(self):
        sys.addaudithook(self._audit)
        self.active = True
        try:
            yield
        finally:
            self.active = False

    @contextmanager
    def val_reads(self):
        require(not self.validating, "Nested PCSS VAL scope")
        self.validating = True
        try:
            yield
        finally:
            self.validating = False

    def _read(self, value):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(value)).resolve()
        if path.is_relative_to(self.root):
            self.cpu.check_read(value)
            return
        layout = {self.val_root, self.val_root / "images", self.val_root / "labels"}
        val_asset = path in self.val_metadata or path in layout or any(
            path.is_relative_to(d) for d in self.val_directories)
        if val_asset:
            require(self.validating, "Pilot attempted a frozen VAL read outside a scheduled pass")
            self.cpu.check_read(value)
        else:
            self.train.check_read(value)

    def _write(self, value, dirfd=-1):
        if not isinstance(value, (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(value))
        if not path.is_absolute() and isinstance(dirfd, int) and dirfd >= 0:
            path = Path(os.readlink(f"/proc/self/fd/{dirfd}")) / path
        if path == Path("/dev/null"):
            return
        self.cpu.check_write(path)

    def _audit(self, event, args):
        if not self.active:
            return
        if event == "open":
            name, _, flags = args
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                self._write(name)
            else:
                self._read(name)
        elif event in ("os.listdir", "os.scandir"):
            self._read(args[0])
        elif event in ("os.remove", "os.rmdir"):
            self._write(args[0], args[1])
        elif event == "os.rename":
            self._write(args[0], args[2])
            self._write(args[1], args[3])
        elif event in ("os.mkdir", "os.chmod"):
            self._write(args[0], args[2])
        elif event in ("os.link", "os.symlink"):
            self._write(args[1], args[-1])
        elif event == "os.truncate":
            self._write(args[0])


def init_state(coco, weights):
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import ModelEMA
    from tools.exp18.checkpoint import state_hash
    from tools.exp18.native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, _legacy_state_hash
    from tools.exp18.optimizer import HeadAwareEMA
    from .integration_cuda import optimizer_for, tensor_tree_cpu, weights_from_file
    from .lambda_audit_cuda import build_j1

    require(torch.__version__ == "2.8.0+cu128" and torchvision.__version__ == "0.23.0+cu128"
            and ultralytics.__version__ == "8.4.117" and torch.cuda.device_count() == 1,
            "Pinned GPU or framework topology differs from prior PCSS")
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti" and torch.version.cuda == "12.8",
            "Pinned RTX 3080 Ti/CUDA runtime differs")
    require(not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
            "Native training TF32 policy differs")
    torch.set_num_threads(2)
    model = build_j1(coco)
    native = {name: value for name, value in model.state_dict().items()
              if not name.startswith(("region_projection.", "pcss_decoder."))}
    projection = {name: value for name, value in model.named_parameters() if name.startswith("region_projection.")}
    ids = {"initial_native_sha256": _legacy_state_hash(native),
           "initial_projection_sha256": _legacy_state_hash(projection),
           "initial_decoder_sha256": state_hash(tensor_tree_cpu(model.pcss_decoder.state_dict())),
           "coco_sha256": sha256(coco)}
    require(ids["initial_native_sha256"] == INITIAL_NATIVE and ids["initial_projection_sha256"] == INITIAL_PROJECTION,
            "Fresh native H200/J1 or SupCon initialization differs")
    require(ids["initial_decoder_sha256"] == "c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb",
            "Frozen shared PCSS Decoder initialization differs")
    optimizer = optimizer_for(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 - epoch / 200.) * .99 + .01)
    scheduler.last_epoch = -1
    ema = HeadAwareEMA(ModelEMA(model), head_prefix="pcss_decoder.")
    scaler = torch.amp.GradScaler("cuda", init_scale=1.)
    return SimpleNamespace(model=model, ema=ema, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                           weights=weights_from_file(weights)), ids


def finite_state(tensors):
    import torch

    groups = [value for value in tensors.values() if value.is_floating_point()]
    return bool(torch.stack([torch.isfinite(x).all() for x in groups]).all()) if groups else True


def checkpoint(arm_root, adapter, bindings, epoch, step):
    import torch
    from tools.exp18.checkpoint import _rng_for_safe_pickle, _tree, backend_state, state_hash

    require(step == epoch * STEPS_PER_EPOCH == adapter.ema.updates, "Checkpoint logical clock differs")
    master = _tree(adapter.model.state_dict(), native=True)
    ema = _tree(adapter.ema.state_dict(), native=True)
    require(finite_state(master) and finite_state(ema["state"]), "Nonfinite MASTER or EMA checkpoint")
    role = {"MASTER": state_hash(master), "EMA": state_hash(ema["state"])}
    data = {"schema": "PCSS_V04_PILOT_CHECKPOINT_V1", "bindings": bindings, "epoch": epoch, "step": step,
            "state": master, "ema": ema, "optimizer": _tree(adapter.optimizer.state_dict(), native=True),
            "scheduler": adapter.scheduler.state_dict(), "scaler": adapter.scaler.state_dict(),
            "rng": _rng_for_safe_pickle(native=True), "backend": backend_state(), "model_config": adapter.model.yaml,
            "class_names": dict(adapter.model.names), "role_state_sha256": role}
    path = arm_root / "checkpoints" / f"E{epoch:03d}.pt"
    with path.open("xb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    sealed = {**receipt(arm_root, path), "epoch": epoch, "step": step, "role_state_sha256": role}
    reopened = torch.load(verify_file(arm_root, sealed), map_location="cpu", weights_only=True)
    require(reopened["bindings"] == bindings and reopened["epoch"] == epoch and reopened["step"] == step
            and reopened["role_state_sha256"] == role and state_hash(reopened["state"]) == role["MASTER"]
            and state_hash(reopened["ema"]["state"]) == role["EMA"]
            and state_hash(reopened["optimizer"]) == state_hash(data["optimizer"])
            and reopened["ema"]["updates"] == step, "Checkpoint round-trip identity differs")
    write_json_exclusive(path.with_suffix(".receipt.json"), sealed)
    fsync_directory(path.parent)
    return sealed


def role_gradients(model):
    import torch

    domains = {"native": [], "backbone": [], "neck": [], "neck16": [], "proto_cv2": [], "decoder": []}
    joints = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        joints.append(grad)
        if name.startswith("pcss_decoder."):
            domains["decoder"].append(grad)
            continue
        domains["native"].append(grad)
        for domain, matches in (("backbone", tuple(f"model.{i}." for i in range(11))),
                                ("neck", tuple(f"model.{i}." for i in range(11, 17))),
                                ("neck16", ("model.16.",)), ("proto_cv2", ("model.23.proto.cv2.",))):
            if name.startswith(matches):
                domains[domain].append(grad)
    values = {}
    for name, gradients in {"joint": joints, **domains}.items():
        values[name] = float(torch.stack(torch._foreach_norm(gradients, 2.)).norm()) if gradients else 0.
    require(all(math.isfinite(v) for v in values.values()), "NaN/Inf in Pilot gradients")
    return values


def train_step(adapter, packet, step, arm, selected_counts, previous):
    import torch
    from tools.exp18.schedule import point
    from .core import IGNORE_INDEX
    from .integration_cuda import finite_loss, move
    from .train_model import forward_train, require_decoder_grad_state

    clock = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    batch, regions, auxiliary = move(packet["native_batch"]), packet["regions"], move(packet["auxiliary"])
    schedule = point(step, 200)
    require(tuple(batch["img"].shape) == (schedule["images"], 3, 640, 640)
            and batch["img"].dtype == torch.uint8, "Native Pilot batch changed")
    batch["img"] = batch["img"].float() / 255.
    normal = auxiliary["normal_images"]
    if normal is not None and normal.dtype == torch.uint8:
        auxiliary["normal_images"] = normal.float() / 255.
    valid = auxiliary["target"].ne(IGNORE_INDEX).flatten(1).any(dim=1)
    if "pair_valid" in auxiliary:
        valid &= auxiliary["pair_valid"]
    classes = torch.bincount(auxiliary["foreground_class"][valid], minlength=7).tolist()
    require(classes[0] == 0 and len(classes) == 7, "Illegal PCSS exposure class")
    evidence = packet["evidence"]
    identity = {"native_batch_sha256": evidence["native_batch_sha256"], "matching_sha256": evidence["matching_sha256"],
                "roi_target_sha256": evidence["target_bytes_sha256"], "n_replay_sha256": evidence["normal_replay_sha256"],
                "trace_sha256": evidence["replay_trace_sha256"]}
    require(sum(selected_counts) == evidence["selected_pair_count"] and all(
        actual <= selected for actual, selected in zip(classes[1:], selected_counts, strict=True)),
        "PCSS active exposure exceeds sealed matching classes")
    if previous is not None:
        require(previous["step"] == step and all(previous[name] == identity[name] for name in IDENTITY_KEYS)
                and previous["class_exposures"] == classes[1:] and previous["selected_class_exposures"] == selected_counts,
                "Pilot-AN replay, ROI, or classes differ from the accepted Pilot-A before the update")
    for group, lr, decay in zip(adapter.optimizer.param_groups, schedule["lr"], schedule["weight_decay"], strict=True):
        require(list(group["betas"]) == schedule["betas"] and group["weight_decay"] == decay
                and group["eps"] == 1e-8, "Pilot AdamW numerical settings differ from H200")
        group["lr"] = lr
    adapter.optimizer.zero_grad(set_to_none=True)
    branch = "a_only" if arm == "pilot_a" else "pcss"
    with torch.autocast("cuda", dtype=torch.float16):
        forward = forward_train(adapter.model, batch, regions, arm=branch, auxiliary=auxiliary,
                                class_weights=adapter.weights, output_size=(16, 16))
        auxiliary_loss = forward["auxiliary"][branch]
        total = forward["main"] + COEFFICIENT * auxiliary_loss["loss"]
    finite_loss(forward)
    require(bool(torch.isfinite(total)), "NaN/Inf in Pilot total loss")
    active = forward["decoder_active"]
    require(int(auxiliary_loss["valid_instances"]) == sum(classes) and active == bool(sum(classes))
            and forward["n_forward"] == (arm == "pilot_an" and active), "Pilot branch or ROI activity differs")
    adapter.scaler.scale(total).backward()
    adapter.scaler.unscale_(adapter.optimizer)
    require_decoder_grad_state(adapter.model, active=active)
    preclip = role_gradients(adapter.model)
    torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 10., error_if_nonfinite=True)
    postclip = role_gradients(adapter.model)
    updates = []
    hook = adapter.optimizer.register_step_post_hook(lambda *_: updates.append(True))
    try:
        adapter.scaler.step(adapter.optimizer)
        adapter.scaler.update()
    finally:
        hook.remove()
    require(len(updates) == 1, "AMP Skip or repeated optimizer update")
    adapter.optimizer.zero_grad(set_to_none=True)
    adapter.ema.set_head_active(active)
    adapter.ema.update(adapter.model)
    require(adapter.ema.updates == step, "Optimizer and EMA clocks differ")
    with torch.no_grad():
        for role in (adapter.model, adapter.ema.ema):
            params = list(role.parameters())
            require(bool(torch.stack(torch._foreach_norm(params, float("inf"))).isfinite().all()),
                    "NaN/Inf in Pilot MASTER or EMA parameters after update")
    torch.cuda.synchronize()
    return {"step": step, "epoch": schedule["epoch"], "batch_index": schedule["batch_index"],
            "images": schedule["images"], "lr": schedule["lr"], **identity,
            "class_exposures": classes[1:], "selected_rois": int(evidence["selected_pair_count"]),
            "selected_class_exposures": selected_counts,
            "active_rois": sum(classes[1:]), "normal_images": len(normal) if forward["n_forward"] else 0,
            "n_bn_unchanged": forward["n_bn_unchanged"],
            "loss": float(total.detach()), "yolo_loss": float(forward["yolo"].detach()),
            "supcon_loss": float(forward["supcon"].detach()), "pcss_loss": float(auxiliary_loss["loss"].detach()),
            "pcss_ce": float(auxiliary_loss["ce"].detach()), "pcss_dice": float(auxiliary_loss["dice"].detach()),
            "amp_skips": 0, "ema_updates": adapter.ema.updates, "decoder_updates": adapter.ema.head_active_updates,
            "preclip": preclip, "postclip": postclip, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "seconds": time.perf_counter() - clock}


def read_candidate_eval(arm_root, jobs, checkpoint_receipt, epoch, best):
    for role in ("MASTER", "EMA"):
        ref = jobs[role + "_STANDARD"]
        data = json_read(verify_file(arm_root, ref))["evaluation"]
        fitness = float(data["box_map"]) + float(data["mask_map"])
        if role not in best or fitness >= best[role]["fitness"]:
            best[role] = {"epoch": epoch, "checkpoint": checkpoint_receipt, "val_receipt": ref, "fitness": fitness}


def set_scratch(arm_root):
    scratch = arm_root / "runtime"
    scratch.mkdir(exist_ok=False)
    for name, target in {
        "YOLO_CONFIG_DIR": "ultralytics", "XDG_CACHE_HOME": "cache", "TMPDIR": "tmp", "TORCH_HOME": "torch",
        "MPLCONFIGDIR": "matplotlib", "TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton",
        "CUDA_CACHE_PATH": "cuda",
    }.items():
        path = scratch / target
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    # tempfile resolves its directory once; route loader and compiler IPC to this arm.
    import tempfile
    tempfile.tempdir = str(scratch / "tmp")
    return scratch


def worker(options):
    root = options.root
    arm = options.arm
    owned = root / arm
    config_marker = json_read(root / "CONFIG.json")
    require(config_marker["profile"] == FROZEN_PROFILE and config_marker["code_commit"] == options.code_commit
            and config_marker["source_sha256"] == source_identity(options), "Pilot code or serialized profile differs")
    profile_sha = digest(FROZEN_PROFILE)
    prior, previous_steps = None, None
    if arm == "pilot_an":
        from .pilot_report import accept_arm
        require((root / "pilot_a" / "ACCEPTED.json").is_file(), "Pilot-A has no acceptance receipt")
        accept_arm(root, "pilot_a", write=False)
        prior = sha256(root / "pilot_a" / "ACCEPTED.json")
        previous_steps = [json.loads(line) for line in (root / "pilot_a" / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(previous_steps) == EPOCHS * STEPS_PER_EPOCH, "Accepted Pilot-A step sequence differs")
    owned.mkdir(exist_ok=False)
    set_scratch(owned)
    started = now()
    clock = time.perf_counter()
    bindings = {"arm_id": arm, "code_commit": options.code_commit, "config_sha256": profile_sha,
                "execution_id": config_marker["execution_id"], "source_sha256": config_marker["source_sha256"],
                "approval_sha256": sha256(root / "CONFIG.json")}
    from tools.exp18.formal_v2 import collect_plan
    frozen = collect_plan(options.historical)[0]["VAL"]
    guard = PilotIO(owned, frozen)
    with guard.scope():
        import torch
        from ultralytics.utils.tal import TaskAlignedAssigner
        from .pilot_packets import PilotPackets
        from .pilot_val import PilotValidation
        from .train_packets import _train_index, adapt_prepared

        assign = TaskAlignedAssigner._forward

        def cuda_tal(assigner, scores, *rest):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return assign(assigner, scores, *rest)

        index = _train_index()
        packets = PilotPackets(owned, bindings=bindings)
        validation = PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                                     frozen=frozen, guard=guard, bindings=bindings)
        adapter, initial = init_state(options.coco, options.weights)
        if prior is not None:
            first = json_read(root / "pilot_a" / "START.json")
            require(all(first[key] == value for key, value in initial.items()), "Pilot-AN Fresh initial state differs from Pilot-A")
        (owned / "checkpoints").mkdir(exist_ok=False)
        e0 = checkpoint(owned, adapter, bindings, 0, 0)
        write_json_exclusive(owned / "START.json", {"arm": arm, "started_at": started, "code_commit": options.code_commit,
            "config_sha256": profile_sha, "bindings": bindings, "from_fresh_coco": True, **initial,
            "prior_acceptance_sha256": prior, "e0_checkpoint": e0})
        best, jobs, selected_totals = {}, None, [0] * 6
        with (owned / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as steps, \
                (owned / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epochs, \
                patch.object(TaskAlignedAssigner, "_forward", cuda_tal):
            for epoch in range(1, EPOCHS + 1):
                require(shutil.disk_usage(root).free > 3 * 1024**3, "Pilot project storage headroom reached")
                epoch_clock = time.perf_counter()
                adapter.model.train()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    adapter.scheduler.step()
                cursor = packets.open_epoch(epoch - 1)
                for offset in range(STEPS_PER_EPOCH):
                    step = (epoch - 1) * STEPS_PER_EPOCH + offset + 1
                    prepared = cursor.next_batch()
                    require(prepared["native"]["step"] == step, "Freeze replay step identity differs")
                    adapted = adapt_prepared(prepared["prepared"], index=index)
                    require(adapted["evidence"]["native_batch_sha256"] == prepared["native"]["augmented_tensors_sha256"]
                            and adapted["evidence"]["matching_sha256"] == prepared["matching_sha256"],
                            "Sealed native data or matching changed before update")
                    selected_counts = [prepared["frozen_exposure_by_class"][str(class_id)] for class_id in (0, 1, 2, 3, 4, 6)]
                    require(prepared["frozen_exposure_by_class"]["5"] == 0, "Tip curl appeared in frozen auxiliary matching")
                    previous = previous_steps[step - 1] if previous_steps is not None else None
                    row = train_step(adapter, adapted, step, arm, selected_counts, previous)
                    selected_totals = [a + b for a, b in zip(selected_totals, selected_counts, strict=True)]
                    append_row(steps, row)
                    del adapted, prepared
                saved = checkpoint(owned, adapter, bindings, epoch, step)
                summary = {"epoch": epoch, "step": step, "checkpoint": saved}
                if epoch in VAL_EPOCHS:
                    jobs = validation.run_epoch(adapter, epoch=epoch, checkpoint_path=verify_file(owned, saved),
                                                role_state_sha256=saved["role_state_sha256"])
                    require(set(jobs) == set(VAL_JOBS), "Formal Pilot VAL job set differs")
                    summary["val"] = jobs
                    read_candidate_eval(owned, jobs, saved, epoch, best)
                summary["seconds"] = time.perf_counter() - epoch_clock
                append_row(epochs, summary)
                print(arm, "E", epoch, "steps", step, "seconds", round(summary["seconds"], 2), "val", "val" in summary,
                      flush=True)
        require(selected_totals == FROZEN_CLASS_COUNTS and jobs is not None
                and set(best) == {"MASTER", "EMA"} and not guard.cpu.events["blocked_TEST"]
                and not guard.train.events["blocked_TEST"], "Pilot endpoint or TEST guard differs")
        write_json_exclusive(owned / "DONE.json", {"arm": arm, "status": "TRAIN_COMPLETE", "effective_updates": step,
            "val_passes": len(VAL_EPOCHS) * len(VAL_JOBS), "TEST": 0, "amp_skips": 0, "started_at": started,
            "finished_at": now(), "seconds": time.perf_counter() - clock, "steps_sha256": sha256(owned / "steps.jsonl"),
            "epochs_sha256": sha256(owned / "epochs.jsonl"), "frozen_class_exposures": selected_totals,
            "endpoint": {"checkpoint": saved, "val": jobs, "best": best}})
        fsync_directory(owned)


def source_identity(options):
    modules = Path(__file__).resolve().parent
    return digest({p.name: sha256(p) for p in sorted(modules.glob("*.py"))})


def supervise(options):
    root = options.root
    require(not root.exists() and root.parent.is_dir(), "Pilot output must be a fresh owned directory")
    require(shutil.disk_usage(root.parent).free > 9 * 1024**3, "Pilot has insufficient workspace headroom")
    require(subprocess.check_output(["git", "-C", str(options.historical), "rev-parse", "HEAD"],
                                   text=True).strip() == HISTORICAL_COMMIT, "Historical code identity differs")
    root.mkdir(exist_ok=False)
    import uuid
    marker = {"profile": FROZEN_PROFILE, "code_commit": options.code_commit,
              "source_sha256": source_identity(options), "execution_id": uuid.uuid4().hex, "started_at": now()}
    write_json_exclusive(root / "CONFIG.json", marker)
    from .pilot_report import accept_arm, compare_report
    with lease(root, create=True):
        for arm in ARMS:
            log = root / f"worker_{arm}.log"
            args = [sys.executable, "-B", "-u", "-m", "tools.pcss_v04.pilot_run", "arm-worker", "--arm", arm,
                    "--root", str(root), "--historical", str(options.historical), "--coco", str(options.coco),
                    "--weights", str(options.weights), "--code-commit", options.code_commit]
            try:
                with log.open("xb") as stream:
                    completed = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                require(completed.returncode == 0, f"{arm} worker exited {completed.returncode}")
                accept_arm(root, arm, write=True)
                print(arm, "ACCEPTED", now(), flush=True)
            except BaseException:
                write_json_exclusive(root / "HOLD.json", {"arm": arm, "at": now(), "log": log.name,
                                      "traceback": traceback.format_exc()})
                raise
        try:
            compare_report(root, root / "comparison")
            write_json_exclusive(root / "PILOT_COMPLETE.json", {"status": "ACCEPTED_TWO_SERIAL_ARMS",
                "arms": list(ARMS), "effective_updates": 2100, "VAL": 80, "TEST": 0,
                "finished_at": now(), "acceptance_sha256": {
                    arm: sha256(root / arm / "ACCEPTED.json") for arm in ARMS}})
        except BaseException:
            write_json_exclusive(root / "HOLD.json", {"arm": None, "at": now(), "traceback": traceback.format_exc()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("supervise", "arm-worker"))
    parser.add_argument("--arm", choices=ARMS)
    for name in ("root", "historical", "coco", "weights"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).absolute())
    parser.add_argument("--code-commit", required=True)
    options = parser.parse_args()
    require(len(options.code_commit) == 40 and all(c in "0123456789abcdef" for c in options.code_commit),
            "Pilot requires a full implementation commit identity")
    if options.operation == "supervise":
        require(options.arm is None, "Pilot supervisor fixes its arm sequence")
        supervise(options)
    else:
        require(options.arm in ARMS and not (options.root / "HOLD.json").exists()
                and not (options.root / "PILOT_COMPLETE.json").exists(), "Pilot arm cannot run outside the active sequence")
        worker(options)


if __name__ == "__main__":
    main()
