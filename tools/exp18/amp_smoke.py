"""Native AMP feasibility only. This module does not authorize training."""
from contextlib import contextmanager
import csv
from importlib import metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

from .amp_gate import Budget, GIB, LIMITS, Permit, memory_evidence, read_bound_json
from .amp_packets import RAW, SealedPackets
from .common import digest, require, sha256, write_json_exclusive


def gpu_inventory():
    cmd = ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"]
    text = subprocess.check_output(cmd, text=True, timeout=5)
    return [(uuid, name, int(total)*1024**2, int(free)*1024**2)
            for uuid, name, total, free in csv.reader(text.splitlines(), skipinitialspace=True)]


def sole_device(expected):
    rows = gpu_inventory()
    require(len(rows) == 1 and rows[0][0] == expected and rows[0][1] == "NVIDIA GeForce RTX 3080 Ti"
            and rows[0][2] == 12 * GIB, "Approved single RTX 3080 Ti identity changed")
    return rows[0]


def resource_preflight(expected):
    uuid, name, total, free = sole_device(expected)
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                        "--format=csv,noheader"], text=True, timeout=5)
    require(not processes.strip(), "GPU has another compute process")
    require(free >= GIB, "GPU baseline has less than the registered safety margin")
    return {"uuid": uuid, "name": name, "total": total, "free": free}


class Samples:
    """NVML management samples, separate from PyTorch allocator high water."""
    def __init__(self, expected):
        self.expected, self.values, self.error = expected, [], None
        self.done = threading.Event()

    def _sample(self):
        self.values.append(sole_device(self.expected)[3])

    def _loop(self):
        while not self.done.wait(.2):
            try:
                self._sample()
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                self.error = exc
                self.done.set()

    def __enter__(self):
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self._sample()
        if self.error is not None:
            raise RuntimeError("Lost GPU management samples") from self.error


@contextmanager
def isolated_io(root):
    """Keep application writes in the authorized output and bar held-out paths."""
    from .guards import TrainOnlyGuard
    guard = TrainOnlyGuard((root,), raw_roots=(RAW,))
    sys.addaudithook(guard._audit)
    guard.active = True
    try:
        yield guard
    finally:
        guard.active = False


def _bind_native_config():
    from .data import RUNTIME_CONFIG, RUNTIME_CONFIG_SHA256, load_runtime_config
    from .native_adapter import COCO_SHA256
    legacy = read_bound_json(RUNTIME_CONFIG, RUNTIME_CONFIG_SHA256)
    require({k: metadata.version(k) for k in ("torch", "torchvision", "ultralytics")} ==
            {"torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128", "ultralytics": "8.4.117"},
            "Native framework version differs")
    repository = Path(__file__).resolve().parents[2]
    previous = json.loads((repository / "results/exp17_j2_repaired_seed42/protocol_candidate_v5.json").read_text(encoding="utf-8"))
    framework = Path(metadata.distribution("ultralytics").locate_file("ultralytics")).resolve(strict=True)
    signatures = previous["framework_sources_sha256"]
    require(bool(signatures) and all(sha256(framework / name) == expected for name, expected in signatures.items()),
            "Native framework source differs from the frozen R5 environment")
    config = {**load_runtime_config(), "weight": legacy["weight"], "framework_sources_sha256": signatures}
    require(sha256(config["weight"]) == COCO_SHA256, "Approved COCO source bytes changed")
    return config


def _bind_config(root):
    from .data import build_dataset
    from .guards import TrainOnlyGuard
    config = _bind_native_config()
    # Setup needs the same lazy TRAIN loader and label metadata as the native trainer.
    # CPU guard bars CUDA and model construction during this metadata setup.
    with TrainOnlyGuard((root,), raw_roots=(RAW,)):
        context = build_dataset(config, root / "dataset", horizon=200)
        context.postcheck()
    return config, context


def _capture_rng():
    from .bn import model_rng_state
    return model_rng_state()


def _restore_rng(state):
    import torch
    from .bn import restore_cpu_rng
    restore_cpu_rng(state["cpu"])
    if state["cuda_initialized"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _validate_case(trainer, packet, arm, budget, baseline, *, model_state, rng):
    import torch
    from .bn import buffer_snapshot, buffers_equal
    from .checkpoint import _tree, state_hash
    from .native_adapter import native_joint_forward
    from .optimizer import validate_gradients

    model = trainer.model
    model.train()
    model.load_state_dict(model_state, strict=True)
    _restore_rng(rng)
    trainer.optimizer.zero_grad(set_to_none=True)
    bn_before = buffer_snapshot(model)
    parameters = lambda: state_hash(_tree(dict(model.named_parameters()), native=True))
    parameter_before = parameters()
    empty = arm == "j1" or not packet["prepared"].plan.a_rows
    n_gradient = []
    def reject_update(*_):
        raise RuntimeError("Optimizer update forbidden in feasibility smoke")
    with trainer.optimizer.register_step_pre_hook(reject_update):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with Samples(baseline["uuid"]) as samples:
            result = native_joint_forward(trainer, packet["prepared"], arm, 1., budget=budget)
            require(result.head_active == (not empty) and bool(torch.isfinite(result.total)), "Unexpected AMP graph activity")
            bn_after = buffer_snapshot(model)
            require(bn_before.keys() == bn_after.keys() and all(
                    int(bn_after[k]["num_batches_tracked"] - b["num_batches_tracked"]) == 1
                    for k, b in bn_before.items()), "A BN did not advance exactly once")
            if not empty:
                require(result.n_p3 is not None and result.n_p3.requires_grad, "Connected N output lost grad")
                result.n_p3.register_hook(lambda grad: n_gradient.append(float(grad.detach().float().norm())))
            scaler = torch.amp.GradScaler("cuda", init_scale=1.)
            budget.take("joint_backward")
            scaler.scale(result.total).backward()
            scaler.unscale_(trainer.optimizer)
            validate_gradients(model, head_active=not empty)
            require(buffers_equal(model, bn_after), "Backward mutated BN buffers")
            require((len(n_gradient) == 1 and math.isfinite(n_gradient[0])) if not empty else not n_gradient,
                    "Unexpected N gradient path")
            require(parameters() == parameter_before and not trainer.optimizer.state, "Smoke changed optimizer or parameters")
            torch.cuda.synchronize()
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
    observed = memory_evidence(total=baseline["total"], free_before=baseline["free"],
        sampled_minimum_free=min(samples.values), peak_allocated=peak_allocated, peak_reserved=peak_reserved)
    shared = {"matching": result.matching_sha256,
              "A_loss": state_hash(_tree((result.yolo, result.supcon), native=True)),
              "A_pool": state_hash(_tree(result.a_raw, native=True)), "N_pool": state_hash(_tree(result.n_raw, native=True)),
              "BN": state_hash(_tree(bn_after, native=True))}
    trainer.optimizer.zero_grad(set_to_none=True)
    return {"arm": arm, "step": packet["step"], "head_active": result.head_active, "memory": observed,
            "memory_samples": len(samples.values), "shared": shared, "N_output_gradient_norm": n_gradient or None,
            "loss": {key: float(getattr(result, key).detach()) for key in ("yolo", "supcon", "state", "total")}}


def run_smoke(permit, profile, protocol):
    require(isinstance(permit, Permit) and permit.stage == "amp_smoke"
            and permit.document["profile_sha256"] == digest(profile), "AMP feasibility has no approved permit")
    from .protocol import validate_protocol
    validate_protocol(protocol)
    require(os.name == "posix", "The engineering protocol requires pinned Linux")
    baseline = resource_preflight(permit.document["gpu_uuid"])
    approved_input = permit.document["train_packets"]
    packets = SealedPackets(approved_input["path"], approved_input["sha256"], profile)
    root = permit.output
    root.mkdir()
    for name, relative in (("YOLO_CONFIG_DIR", "ultralytics"), ("XDG_CACHE_HOME", "cache"),
                           ("TORCH_HOME", "torch"), ("TMPDIR", "tmp"), ("TMP", "tmp"),
                           ("TEMP", "tmp"), ("MPLCONFIGDIR", "matplotlib")):
        location = root / relative
        location.mkdir(exist_ok=True)  # TMPDIR, TMP and TEMP share the run's private directory.
        os.environ[name] = str(location)
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    from .guards import configure_retained_tempdir
    configure_retained_tempdir(root / "tmp")
    reservations = root / "attempts.jsonl"
    with reservations.open("xb") as stream:
        os.fsync(stream.fileno())

    def reserve(name, ordinal):
        row = {"operation": name, "ordinal": ordinal, "approval_sha256": permit.sha256}
        with reservations.open("ab") as stream:
            stream.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())

    budget, observations, pairing = Budget(reserve=reserve), [], {}
    from .native_adapter import RetainedRunLease, native_trainer_factory, _legacy_state_hash, INITIAL_NATIVE, INITIAL_PROJECTION
    from .model import native_state_dict
    from .checkpoint import _tree, state_hash
    import torch
    import gc
    require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and not torch.cuda.is_initialized(), "Smoke requires the pinned fresh CUDA runtime")
    with RetainedRunLease(root / "run.lock", {"approval_sha256": permit.sha256}, create=True) as lease:
        try:
            # Bind metadata before CUDA initialization. No raw VAL/TEST data.
            config, context = _bind_config(root)
            with isolated_io(root):
                cpu_packets = {}
                for case in profile["cases"]:
                    budget.take("prepared_packet_load")
                    cpu_packets[case["step"]] = packets.load(case["step"])
                require(not torch.cuda.is_initialized(), "TRAIN package loading initialized CUDA")
                budget.take("cuda_init")
                with Samples(baseline["uuid"]) as cuda_samples:
                    torch.cuda.init()
                require(min(cuda_samples.values) >= GIB, "CUDA initialization fell below the device margin")
                shared_initial, initialization = {}, []
                for arm in protocol["arms"]:
                    require(sole_device(baseline["uuid"])[3] >= GIB, "GPU headroom lost before the next arm")
                    with Samples(baseline["uuid"]) as init_samples:
                        trainer = native_trainer_factory(context, config, protocol, root / arm, arm,
                                                         lease=lease, engineering=permit, budget=budget)
                        require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == baseline["name"],
                                "Torch and NVML device identity differ")
                        native_sha = _legacy_state_hash(native_state_dict(trainer.model))
                        projection = {n: p for n, p in trainer.model.named_parameters() if n.startswith("region_projection.")}
                        require(native_sha == INITIAL_NATIVE and _legacy_state_hash(projection) == INITIAL_PROJECTION,
                                "Fresh native or projection state differs from the sealed J1 reference")
                        initial = _tree(trainer.model.state_dict(), native=True)
                        rng = _capture_rng()
                        if arm != "j1":
                            head_sha = state_hash(initial["state_head.weight"])
                            if shared_initial:
                                require(head_sha == shared_initial["head"], "True/Shuffled head initialization differs")
                            shared_initial["head"] = head_sha
                        torch.cuda.synchronize()
                    initialization.append({"arm": arm, "native_sha256": native_sha, "head_sha256": shared_initial.get("head"),
                                           "sampled_minimum_free": min(init_samples.values)})
                    require(min(init_samples.values) >= GIB, "Initialization fell below device margin")
                    for case in profile["cases"]:
                        if arm not in case["arms"]:
                            continue
                        step = case["step"]
                        observed = _validate_case(trainer, cpu_packets[step], arm, budget, baseline,
                                                  model_state=initial, rng=rng)
                        observations.append(observed)
                        write_json_exclusive(root / f"case_{step:04d}_{arm}.json", observed)
                        require(observed["memory"]["passes"], "Measured AMP memory margin is below 1 GiB")
                        if arm == "a1_true":
                            pairing[step] = observed["shared"]
                        elif arm == "a1_shuffled":
                            require(pairing[step] == observed["shared"], "True/Shuffled shared A/N or BN state differs")
                    del trainer, initial, rng, projection
                    gc.collect()
                    torch.cuda.empty_cache()
                context.postcheck()
                counts = {k: budget.counts[k] for k in LIMITS}
                require(all(counts[k] == v for k, v in LIMITS.items() if k != "stride_forward"),
                        "Experiment did not execute the preregistered AMP cases")
                report = {"status": "AMP_FEASIBILITY_PASS", "approval_sha256": permit.sha256, "counts": counts,
                          "baseline": baseline, "initialization": initialization, "cases": observations,
                          "lambda_state": None, "formal_training_authorized": False}
                write_json_exclusive(root / "smoke.json", report)
                return report
        except BaseException as exc:
            write_json_exclusive(root / "hold.json", {"status": "HOLD", "reason": str(exc),
                                                       "counts": dict(budget.counts), "completed_cases": observations})
            raise
