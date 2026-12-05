"""Run one cold-cache synthetic CUDA ROIAlign forward/backward case."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import platform
import stat
import sys
from time import perf_counter

from isolated_cache_guard import activate


CACHE_VARIABLES = ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
SENTINEL = ".cache_root_keep"
ROI_PARAMETERS = {"output_size": (16, 16), "spatial_scale": 0.25,
                  "sampling_ratio": 2, "aligned": True}


def json_float(value):
    return value if math.isfinite(value) else str(value)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def snapshot():
    state = {}
    for name in CACHE_VARIABLES:
        root = Path(os.environ[name])
        sizes = {}
        directories = []
        for current, children, files in os.walk(root):
            relative = Path(current).relative_to(root)
            directories.extend(str(relative / child) for child in children)
            for filename in files:
                path = Path(current) / filename
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode) and path != root / SENTINEL:
                    sizes[str(path.relative_to(root))] = info.st_size
        keep = (root / SENTINEL).lstat()
        state[name] = {
            "root": str(root), "root_inode": root.stat().st_ino,
            "sentinel_inode": keep.st_ino, "sentinel_bytes": keep.st_size,
            "directories": sorted(directories), "files": dict(sorted(sizes.items())),
        }
    return state


def configure_backend(torch):
    # Policy recorded in the historical E170 restore receipt.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "matmul_allow_fp16_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "matmul_allow_bf16_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def run_case(work, count, receipt):
    activate(work)
    os.environ["TORCH_LOGS"] = "aot_graphs,output_code"
    receipt["cache_before"] = snapshot()
    require(all(not x["files"] and not x["directories"] for x in receipt["cache_before"].values()),
            "Synthetic case did not start with fresh cache roots")

    import torch
    import torchvision
    import triton

    versions = {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "triton": triton.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
    }
    receipt["versions"] = versions
    require(versions == {
        "python": "3.12.3", "torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128",
        "triton": "3.4.0", "cuda": "12.8", "cudnn": 91002,
    }, "Synthetic preflight software identity differs from the historical run")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "Expected exactly one CUDA device")
    receipt["gpu"] = torch.cuda.get_device_name(0)
    require(receipt["gpu"] == "NVIDIA GeForce RTX 3080 Ti", "Historical GPU model differs")
    receipt["backend"] = configure_backend(torch)
    torch.cuda.reset_peak_memory_stats()

    feature_shape = (64, 160, 160)
    feature_a = torch.full((32, *feature_shape), 2.0, device="cuda",
                           dtype=torch.float32, requires_grad=True)
    feature_n = torch.full((count, *feature_shape), 1.0, device="cuda",
                           dtype=torch.float32, requires_grad=True)
    boxes = torch.tensor([[index, 64 + 8 * index, 64, 192 + 8 * index, 192]
                          for index in range(count)], device="cuda", dtype=torch.float32)
    roi_module = importlib.import_module("torchvision.ops.roi_align")
    lazy_roi = roi_module._roi_align

    torch.cuda.synchronize()
    receipt["forward_calls"] += 1
    forward_start = perf_counter()
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
        with torch.autocast("cuda", enabled=False):
            pooled_a = torchvision.ops.roi_align(feature_a.float(), boxes, **ROI_PARAMETERS)
            pooled_n = torchvision.ops.roi_align(feature_n.detach().float(), boxes, **ROI_PARAMETERS)
        difference = pooled_a - pooled_n
    torch.cuda.synchronize()
    receipt["forward_seconds"] = perf_counter() - forward_start
    receipt["cache_after_forward"] = snapshot()
    receipt["roi_route"] = {
        "lazy_wrapper_replaced": lazy_roi is not roi_module._roi_align,
        "a_grad_fn": type(pooled_a.grad_fn).__name__,
        "n_requires_grad": pooled_n.requires_grad,
    }
    require(receipt["roi_route"]["lazy_wrapper_replaced"]
            and receipt["roi_route"]["a_grad_fn"] == "CompiledFunctionBackward",
            "Expected torchvision lazy torch.compile with AOT autograd")
    require(tuple(difference.shape) == (count, 64, 16, 16)
            and pooled_a.dtype == pooled_n.dtype == difference.dtype == torch.float32
            and not pooled_n.requires_grad,
            "Unexpected ROIAlign output dtype, shape or gradient path")
    receipt["features"] = {"a_shape": list(feature_a.shape), "n_shape": list(feature_n.shape),
                           "output_shape": list(difference.shape), "output_dtype": str(difference.dtype)}

    loss = difference.sum()
    receipt["loss"] = json_float(loss.item())
    expected = count * 64 * 16 * 16
    require(receipt["loss"] == expected, "Synthetic constant-feature ROIAlign oracle differs")
    receipt["backward_calls"] += 1
    backward_start = perf_counter()
    loss.backward()
    torch.cuda.synchronize()
    receipt["backward_seconds"] = perf_counter() - backward_start
    receipt["cache_after_backward"] = snapshot()
    receipt["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    receipt["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    require(feature_a.grad is not None, "A leaf has no gradient")
    receipt["gradients"] = {
        "a_finite": torch.isfinite(feature_a.grad).all().item(),
        "a_nonzero_count": torch.count_nonzero(feature_a.grad).item(),
        "a_min": json_float(feature_a.grad.min().item()),
        "a_max": json_float(feature_a.grad.max().item()),
        "a_sum": json_float(feature_a.grad.sum().item()),
        "n_grad_is_none": feature_n.grad is None,
    }
    gradients = receipt["gradients"]
    require(gradients["a_finite"] and gradients["a_nonzero_count"] > 0
            and gradients["n_grad_is_none"], "A/N gradient invariants failed")
    for key, root in receipt["cache_before"].items():
        final = receipt["cache_after_backward"][key]
        require((root["root_inode"], root["sentinel_inode"], root["sentinel_bytes"])
                == (final["root_inode"], final["sentinel_inode"], final["sentinel_bytes"]),
                "Cache root or keep sentinel identity changed")
    receipt["status"] = "PASS_SYNTHETIC_COMPUTATION"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=(2, 5), required=True)
    args = parser.parse_args()
    receipt = {
        "status": "HOLD", "roi_count": args.count, "synthetic_n_count": args.count,
        "roi_parameters": ROI_PARAMETERS, "outer_cuda_autocast": "torch.float16",
        "roi_autocast_enabled": False, "optimizer_updates": 0, "real_data_reads": 0,
        "forward_calls": 0, "backward_calls": 0,
    }
    try:
        run_case(args.work, args.count, receipt)
    except Exception as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

