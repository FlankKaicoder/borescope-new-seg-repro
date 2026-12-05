"""Read-only observations around a single caller-owned historical TRAIN forward."""

from collections.abc import Mapping
from contextlib import ExitStack
import json
import linecache
import math
from pathlib import Path
import sys
from unittest.mock import patch
import weakref

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes


_CHUNK_ELEMENTS = 1 << 18
_UNINITIALIZED = {
    "aten::empty", "aten::empty_like", "aten::empty_permuted", "aten::empty_strided",
    "aten::new_empty", "aten::new_empty_strided", "aten::resize_", "aten::resize_as_",
}
_VIEW_ONLY = {
    "aten::alias", "aten::as_strided", "aten::detach", "aten::expand", "aten::narrow",
    "aten::permute", "aten::select", "aten::slice", "aten::split", "aten::split_with_sizes",
    "aten::squeeze", "aten::t", "aten::transpose", "aten::unbind", "aten::unsqueeze",
    "aten::view", "aten::_unsafe_view",
}


class _StopObservation(Exception):
    """Stop before any later historical operators or module hooks can run."""


def _walk_tensors(value, label):
    if isinstance(value, torch.Tensor):
        yield label, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _walk_tensors(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _walk_tensors(item, f"{label}[{index}]")


def _walk_infinite_literals(value, label):
    if isinstance(value, float) and not math.isfinite(value):
        yield {"path": label, "literal": str(value)}
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _walk_infinite_literals(item, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _walk_infinite_literals(item, f"{label}[{index}]")


def _blocks(tensor):
    pending = [tensor]
    while pending:
        block = pending.pop()
        if block.numel() <= _CHUNK_ELEMENTS:
            yield block
            continue
        dimension = max(range(block.ndim), key=block.shape.__getitem__)
        pending.extend(reversed(block.split((block.shape[dimension] + 1) // 2, dim=dimension)))


def _tensor_summary(tensor, path, *, unknown=False):
    result = {
        "path": path, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
        "device": str(tensor.device), "numel": tensor.numel(),
        "nan_count": None, "positive_inf_count": None, "negative_inf_count": None,
        "finite_count": None, "finite_min": None, "finite_max": None,
    }
    if unknown:
        return {**result, "status": "UNINITIALIZED_STORAGE_NOT_SCANNED"}
    if tensor.layout != torch.strided or tensor.is_complex() or tensor.device.type == "meta":
        raise ValueError(f"Unsupported storage for forensic tensor {path}: {tensor.layout}/{tensor.dtype}/{tensor.device}")

    counts = dict(nan_count=0, positive_inf_count=0, negative_inf_count=0, finite_count=0)
    low, high = None, None
    # Restrict CPU copies and any staging allocation to a bounded slice. In
    # particular, avoid flattening a large non-contiguous CUDA activation.
    with torch._C._DisableTorchDispatch(), torch.no_grad():
        for block in _blocks(tensor.detach()):
            host = block.to(device="cpu")
            if host.dtype == torch.bfloat16:
                host = host.float()  # only observational conversion, never an operand of the historical model
            values = host.resolve_conj().resolve_neg().numpy()
            if not values.size:
                continue
            if tensor.is_floating_point():
                finite_mask = np.isfinite(values)
                counts["nan_count"] += int(np.count_nonzero(np.isnan(values)))
                counts["positive_inf_count"] += int(np.count_nonzero(np.isposinf(values)))
                counts["negative_inf_count"] += int(np.count_nonzero(np.isneginf(values)))
                if not finite_mask.all():
                    values = values[finite_mask]
            counts["finite_count"] += int(values.size)
            if values.size:
                block_min, block_max = values.min().item(), values.max().item()
                low = block_min if low is None else min(low, block_min)
                high = block_max if high is None else max(high, block_max)
    has_nonfinite = any(counts[key] for key in ("nan_count", "positive_inf_count", "negative_inf_count"))
    return {
        **result, **counts, "finite_min": low, "finite_max": high,
        "status": "NONFINITE" if has_nonfinite else "FINITE",
    }


def _sites():
    """Include pinned model/criterion call sites while excluding observer frames."""
    frame = sys._getframe(1)
    sites = []
    while frame is not None:
        filename = frame.f_code.co_filename
        parts = filename.replace("\\", "/")
        if "/ultralytics/" in parts or parts.endswith(("/pcss_v04/train_model.py", "/tools/exp15/regions.py")):
            sites.append({
                "file": filename, "function": frame.f_code.co_name, "qualified_function": frame.f_code.co_qualname,
                "line": frame.f_lineno, "source": linecache.getline(filename, frame.f_lineno).strip(),
            })
        frame = frame.f_back
    return sites[:10]


def _is_verified_supcon_sentinel(schema_name, args, kwargs, output, sites):
    """Only admit the known mask fill if its exact nonfinite pattern is expected."""
    if schema_name != "aten::masked_fill" or not any(
        site["file"].replace("\\", "/").endswith("/tools/exp15/regions.py")
        and site["function"] == "supervised_contrast"
        and site["source"] == "per_anchor = logits.masked_fill(~candidates, -torch.inf).logsumexp(dim=1)"
        for site in sites
    ):
        return False
    logits = args[0] if len(args) > 0 else kwargs.get("self")
    mask = args[1] if len(args) > 1 else kwargs.get("mask")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    if not (
        isinstance(logits, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and mask.dtype == torch.bool
        and isinstance(value, float)
        and value == -math.inf
        and isinstance(output, torch.Tensor)
    ):
        return False
    with torch._C._DisableTorchDispatch(), torch.no_grad():
        active_mask = torch.broadcast_to(mask, output.shape)
        return (
            bool(torch.isfinite(logits).all())
            and not bool(torch.isnan(output).any())
            and not bool(torch.isposinf(output).any())
            and torch.equal(torch.isneginf(output), active_mask)
        )


class _Observer(TorchDispatchMode):
    def __init__(self, model, stream):
        super().__init__()
        self.stream = stream
        self.event_index = 0
        self.operation_count = 0
        self.hook_count = 0
        self.first_nonfinite = None
        self.first_hook_nonfinite = None
        self.stop_evidence = None
        self.module_stack = []
        self.uninitialized = {}
        self.output = None
        self.forward_calls = 0
        self.hook_names = []
        self.head = next((name for name, module in model.named_modules() if module is model.model[-1]), "model.23")

    def _event(self, tag, **values):
        self.event_index += 1
        evidence = {"sequence": self.event_index, "event": tag, **values}
        self.stream.write(json.dumps(evidence, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        return evidence

    @staticmethod
    def _storage(tensor):
        return tensor.untyped_storage()._cdata if tensor.layout == torch.strided and tensor.device.type != "meta" else None

    def _unknown(self, tensor):
        key = self._storage(tensor)
        refs = self.uninitialized.get(key)
        if not refs:
            return False
        valid = [ref for ref in refs if ref() is not None]
        if not valid:
            self.uninitialized.pop(key, None)
            return False
        if not any(ref() is tensor for ref in valid):
            valid.append(weakref.ref(tensor))
        self.uninitialized[key] = valid
        return True

    def _scope(self, sites):
        functions = {site["function"] for site in sites}
        if {"single_mask_loss", "calculate_segmentation_loss"} & functions:
            return "YOLO_SEGMENTATION_LOSS"
        if any(site["file"].replace("\\", "/").endswith("/utils/tal.py") for site in sites):
            return "YOLO_TAL_SHARED_ASSIGNMENT"
        if any(site["qualified_function"].startswith("DFLoss.") for site in sites):
            return "YOLO_DFL_LOSS"
        box_site = next((site for site in sites if site["qualified_function"] == "BboxLoss.forward"), None)
        if box_site is not None:
            source = box_site["source"]
            if any(token in source for token in ("loss_iou", "iou =", "bbox_iou(")) and "loss_dfl" not in source:
                return "YOLO_BOX_LOSS"
            if "loss_dfl" in source and "loss_iou" not in source:
                return "YOLO_DFL_LOSS"
            return "YOLO_BOX_DFL_SHARED_LOSS"
        if "get_assigned_targets_and_loss" in functions:
            if any("bce_loss" in site["source"] or "self.bce(" in site["source"] for site in sites):
                return "YOLO_CLASSIFICATION_LOSS"
            if "bbox_decode" in functions:
                return "YOLO_BOX_DECODE_SHARED_ASSIGNMENT"
            return "YOLO_DETECTION_LOSS_BOX_CLS_DFL"
        if any(site["file"].replace("\\", "/").endswith("/utils/loss.py") for site in sites):
            return "YOLO_CRITERION"
        if any(site["function"] == "_apply_decoder" and "roi_align(" in site["source"] for site in sites):
            return "PCSS_COMPILED_ROIALIGN"
        if any("yolo.sum(" in site["source"] for site in sites):
            return "YOLO_AGGREGATE"
        active = next((row["name"] for row in reversed(self.module_stack) if row["name"]), "")
        if active == self.head or active.startswith(self.head + "."):
            suffix = active.removeprefix(self.head).lstrip(".").split(".", 1)[0]
            return {
                "proto": "SEGMENT_PROTO", "cv2": "DETECT_BOX_HEAD", "cv3": "DETECT_CLASS_HEAD",
                "cv4": "SEGMENT_MASK_COEFFICIENT_HEAD",
            }.get(suffix, "DETECT_SEGMENT_HEAD")
        model_index = active.split(".")
        if len(model_index) >= 2 and model_index[0] == "model" and model_index[1].isdecimal():
            return "BACKBONE" if int(model_index[1]) <= 10 else "NECK"
        return "FORWARD_OTHER"

    def _summaries(self, value, label, *, floats_only=False):
        summaries = []
        for path, tensor in _walk_tensors(value, label):
            if floats_only and not tensor.is_floating_point() and not tensor.is_complex():
                continue
            try:
                summaries.append(_tensor_summary(tensor, path, unknown=self._unknown(tensor)))
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                self._stop_oom(exc, None, "observer_tensor_summary")
        return summaries

    def _failure(self, kind, *, inputs, outputs, event_sequence, module=None, operator=None, sites=(), literals=()):
        first = {
            "detection_boundary": kind, "observed_event_sequence": event_sequence,
            "operation_index": self.operation_count, "module": module, "operator": operator,
            "module_path": [entry["name"] for entry in self.module_stack], "python_sites": list(sites),
            "scope": self._scope(sites), "inputs": inputs, "outputs": outputs,
            "nonfinite_scalar_operands": list(literals),
        }
        if kind.startswith("MODULE_"):
            self.first_hook_nonfinite = first
        if first["scope"] == "YOLO_AGGREGATE" and outputs:
            self.output = {"yolo_aggregate": outputs[0], "native_loss_parts": []}
        self.first_nonfinite = first
        self._event("first_nonfinite", **first)
        self.stream.flush()
        raise _StopObservation(kind)

    @staticmethod
    def _bad(rows):
        return any(row["status"] == "NONFINITE" for row in rows)

    def hook_pre(self, module_id, names, args, kwargs):
        self.hook_count += 1
        rows = self._summaries((args, kwargs), "input")
        parent = self.module_stack[-1]["name"] if self.module_stack else None
        # Ultralytics Conv.default_act can be the same object across branches.
        # Keep one actual hook and resolve its alias from the live call stack.
        name = next((path for path in names if path.rpartition(".")[0] == parent), names[0])
        frame = {"name": name, "module_id": module_id, "inputs": rows}
        self.module_stack.append(frame)
        event = self._event("module_pre", module=name, module_path=[entry["name"] for entry in self.module_stack],
                            inputs=rows, hook_index=self.hook_count)
        if self._bad(rows):
            self._failure("MODULE_INPUT", module=name, inputs=rows, outputs=[], event_sequence=event["sequence"], sites=_sites())

    def hook_post(self, module_id, output):
        if not self.module_stack or self.module_stack[-1]["module_id"] != module_id:
            raise RuntimeError("Module hook post event does not match the active pre event")
        self.hook_count += 1
        inputs = self.module_stack[-1]["inputs"]
        name = self.module_stack[-1]["name"]
        rows = self._summaries(output, "output")
        event = self._event("module_post", module=name, module_path=[entry["name"] for entry in self.module_stack],
                            outputs=rows, hook_index=self.hook_count)
        if self._bad(rows):
            self._failure("MODULE_OUTPUT", module=name, inputs=inputs, outputs=rows,
                          event_sequence=event["sequence"], sites=_sites())
        self.module_stack.pop()

    def _stop_oom(self, error, operator, location):
        # A RuntimeError can cause native TAL to try a CPU fallback. Keep
        # the diagnostic on the one authorized CUDA forward.
        self.stop_evidence = self._event(
            "cuda_oom", operator=operator, operation_index=self.operation_count, location=location,
            module_path=[entry["name"] for entry in self.module_stack], python_sites=_sites(),
            message=str(error),
        )
        raise _StopObservation("CUDA_OOM_NO_FALLBACK") from error

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try:
            return self._observe_operator(func, args, kwargs or {})
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            self._stop_oom(exc, str(func), "historical_operator_or_operator_probe")

    def _observe_operator(self, func, args, arguments):
        self.operation_count += 1
        schema = func._schema
        name = schema.name
        overload = str(func)
        operation = self.operation_count
        context = [entry["name"] for entry in self.module_stack]
        path = (args, arguments)
        written = []
        for index, argument in enumerate(schema.arguments):
            if argument.alias_info is None or not argument.alias_info.is_write:
                continue
            value = args[index] if index < len(args) else arguments.get(argument.name)
            written.extend(_walk_tensors(value, f"written.{argument.name}"))
        prior_inputs = self._summaries(path, "input") if written else None
        output = func(*args, **arguments)
        output_tensors = list(_walk_tensors(output, "output"))
        if name in _UNINITIALIZED:
            for _, tensor in output_tensors:
                self.uninitialized[self._storage(tensor)] = [weakref.ref(tensor)]
            self._event("operator", operator=overload, operation_index=operation, module_path=context,
                        python_sites=_sites(), scan="UNINITIALIZED_STORAGE_NOT_SCANNED")
            return output

        # A view of an allocator-only tensor is still uninitialized. An actual
        # write initializes the used tensor and is observed immediately below.
        if name not in _VIEW_ONLY:
            for _, tensor in written:
                self.uninitialized.pop(self._storage(tensor), None)
        rows = self._summaries(output, "output", floats_only=True)
        output_ids = {id(tensor) for _, tensor in output_tensors}
        rows.extend(_tensor_summary(tensor, path, unknown=self._unknown(tensor)) for path, tensor in written
                    if id(tensor) not in output_ids and tensor.is_floating_point())
        sites = _sites()
        event = self._event("operator", operator=overload, operation_index=operation, module_path=context,
                            python_sites=sites, outputs=rows)
        if self._bad(rows):
            if _is_verified_supcon_sentinel(name, args, arguments, output, sites):
                self._event("legitimate_supcon_mask_sentinel", operator=overload, operation_index=operation,
                            operator_event_sequence=event["sequence"], outputs=rows)
            else:
                inputs = prior_inputs if prior_inputs is not None else self._summaries(path, "input")
                self._failure("ATEN_OUTPUT", inputs=inputs, outputs=rows, event_sequence=event["sequence"],
                              operator=overload, sites=sites, literals=list(_walk_infinite_literals(path, "input")))
        return output

    def _compiled_roi_boundary(self, original, args, kwargs):
        # Dynamo 2.8 skips frames under a non-infra TorchDispatchMode. Suspend
        # modes only at this original call to preserve its historical compile route.
        try:
            with _disable_current_modes():
                output = original(*args, **kwargs)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            self._stop_oom(exc, "torchvision.ops.roi_align", "opaque_compiled_roi_boundary")
        rows = self._summaries(output, "output")
        sites = _sites()
        event = self._event("opaque_compiled_roi_output", operator="torchvision.ops.roi_align",
                            python_sites=sites, outputs=rows)
        if self._bad(rows):
            self._failure("OPAQUE_COMPILED_ROI_OUTPUT", inputs=self._summaries((args, kwargs), "input"),
                          outputs=rows, event_sequence=event["sequence"],
                          operator="torchvision.ops.roi_align", sites=sites)
        return output

    def run(self, model, forward, inputs):
        self._event("observer_configuration", supported_boundary="ATen or module output; not an internal fused CUDA instruction",
                    cpu_observation_chunk_elements=_CHUNK_ELEMENTS,
                    uninitialized_operations=sorted(_UNINITIALIZED), native_forward_calls_allowed=1)
        try:
            rows = self._summaries(inputs, "prepared_input")
            event = self._event("prepared_inputs", inputs=rows)
            if self._bad(rows):
                self._failure("PREPARED_INPUT", inputs=rows, outputs=[], event_sequence=event["sequence"])
            with ExitStack() as stack:
                aliases = {}
                for name, module in model.named_modules(remove_duplicate=False):
                    aliases.setdefault(id(module), (module, []))[1].append(name)
                for module_id, (module, names) in aliases.items():
                    def pre(_module, args, kwargs, identity=module_id, qualified=tuple(names)):
                        self.hook_pre(identity, qualified, args, kwargs)

                    def post(_module, _args, output, identity=module_id):
                        self.hook_post(identity, output)

                    stack.callback(module.register_forward_pre_hook(pre, with_kwargs=True).remove)
                    stack.callback(module.register_forward_hook(post).remove)
                    self.hook_names.extend(names)
                from torchvision import ops
                original_roi_align = ops.roi_align

                def observed_roi_align(*args, **kwargs):
                    return self._compiled_roi_boundary(original_roi_align, args, kwargs)

                stack.enter_context(patch.object(ops, "roi_align", observed_roi_align))
                self.forward_calls = 1
                with self:
                    result = forward()
            rows = self._summaries(result, "forward_output")
            event = self._event("forward_return", outputs=rows)
            self.output = {
                "yolo_aggregate": next((row for row in rows if row["path"] == "forward_output.yolo"), None),
                "native_loss_parts": [row for row in rows if row["path"].startswith("forward_output.native_parts")],
            }
            if self._bad(rows):
                self._failure("TRAIN_FORWARD_RETURN", inputs=[], outputs=rows, event_sequence=event["sequence"])
            status = "FORWARD_RETURNED_FINITE"
        except _StopObservation as exc:
            status = "STOPPED_AT_FIRST_OBSERVED_NONFINITE" if self.first_nonfinite is not None else str(exc)
        except (RuntimeError, ValueError, TypeError, MemoryError) as exc:
            status = "OBSERVER_OR_FORWARD_ERROR"
            self.stop_evidence = self._event("diagnostic_error", type=type(exc).__name__, message=str(exc),
                                             module_path=[entry["name"] for entry in self.module_stack])
        return {
            "status": status, "forward_calls": self.forward_calls,
            "op_count": self.operation_count, "module_hook_events": self.hook_count,
            "instrumented_module_paths": self.hook_names,
            "first_nonfinite": self.first_nonfinite,
            "first_hook_nonfinite": self.first_hook_nonfinite,
            "final_yolo": self.output,
            "stop_evidence": self.stop_evidence,
            "observation_log": "observer_events.jsonl",
        }


def observe_once(model, forward, inputs, log_dir):
    """Invoke the historical zero-argument forward closure once with fail-fast probes."""
    destination = Path(log_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "observer_events.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        return _Observer(model, stream).run(model, forward, inputs)
