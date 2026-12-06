"""Verify and summarize local receipts from a completed E172–E200 repair run."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


EPOCHS = tuple(range(172, 201))
VAL_EPOCHS = (175, 180, 185, 190, 195, 200)
JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
AUX_CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Corrosion")
VAL_CLASSES = (*AUX_CLASSES[:5], "Tip curl", "corrosion")
METRICS = ("box_map50", "box_map", "mask_map50", "mask_map", "box_precision", "box_recall",
           "mask_precision", "mask_recall")
LOSS = ("yolo_loss", "supcon_loss", "pcss_loss", "pcss_ce", "pcss_dice", "loss")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def stats(values):
    require(values and all(math.isfinite(x) for x in values), "Missing or nonfinite numeric evidence")
    return dict(min=min(values), median=median(values), mean=mean(values), max=max(values))


def ledger(arm, name, done):
    path = arm / f"{name}.jsonl"
    require(sha256(path) == done[f"{name}_sha256"], f"{path.name} SHA256 differs")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def tensor_range(row, name, dtype=None):
    require(row["finite"] is True and math.isfinite(row["min"]) and math.isfinite(row["max"])
            and row["min"] <= row["max"] and (dtype is None or row["dtype"] == dtype), name)


def train_summary(steps, done):
    require(len(steps) == 609, "Expected 609 new update receipts")
    exposure, ranges = [0] * 6, {branch: [] for branch in ("A", "N")}
    previous_decoder = steps[0]["training"]["decoder_updates"] - int(steps[0]["decoder_active"])
    for step, evidence in enumerate(steps, 3592):
        epoch, offset = divmod(step - 1, 21)
        row = evidence["training"]
        active = evidence["decoder_active"]
        previous_decoder += int(active)
        require(evidence["step"] == row["step"] == row["ema_updates"] == step
                and evidence["epoch"] == row["epoch"] == epoch + 1
                and evidence["batch_index"] == row["batch_index"] == offset
                and evidence["cursor_after"] == offset + 1 and row["images"] == (28 if offset == 20 else 32)
                and evidence["amp_skips"] == row["amp_skips"] == 0 and evidence["optimizer_calls"] == 1
                and evidence["gradient_observations"] == 2 and row["decoder_updates"] == previous_decoder
                and set(evidence["A_bn_counter_deltas"]) == {"1"}, f"Update{step} state or AMP gate differs")
        require(active == bool(row["active_rois"])
                and evidence["N_BN_buffers_bitwise_unchanged"] is (True if active else None)
                and evidence["N_graph_absent"] is (True if active else None), f"Update{step} A/N constraints differ")
        require(all(math.isfinite(x) for x in [*(row[k] for k in LOSS), *row["preclip"].values(),
                                               *row["postclip"].values(), *evidence["native_loss_parts"].values()]),
                f"Update{step} nonfinite gradient or loss receipt")
        require(all(evidence["state_validation_counts"][key] > 0 for key in
                    ("master_parameters", "master_buffers", "ema_parameters", "ema_buffers", "optimizer_tensors")),
                f"Update{step} state validation coverage differs")
        proto = evidence["proto_cv2"]
        require(proto["step"] == step and len(proto["cv3"]) == 1
                and [row["branch"] for row in proto["cv2_calls"]] == (["A", "N"] if active else ["A"])
                and set(proto["a_backward"]) == {"conv_fp32", "recast"}, f"Update{step} Proto coverage differs")
        fp32, fp16 = "torch.float32", "torch.float16"
        for call in proto["cv2_calls"]:
            branch = call["branch"]
            require(call["grad_enabled"] is (branch == "A"), f"Update{step} Proto {branch} grad scope differs")
            for name, dtype in zip(("input", "conv_fp32", "bn_fp32", "silu_fp32", "recast"),
                                   (fp16, fp32, fp32, fp32, fp16), strict=True):
                tensor_range(call[name], f"Update{step} Proto {branch} {name}", dtype)
                require(call[name]["requires_grad"] is (branch == "A"),
                        f"Update{step} Proto {branch} {name} graph differs")
            ranges[branch].append(call["conv_fp32"])
        tensor_range(proto["cv3"][0]["output"], f"Update{step} Proto.cv3 output", fp16)
        for name, dtype in (("conv_fp32", fp32), ("recast", fp16)):
            tensor_range(proto["a_backward"][name], f"Update{step} Proto A gradient {name}", dtype)
        exposure = [x + y for x, y in zip(exposure, row["selected_class_exposures"], strict=True)]
    require(exposure == done["frozen_class_exposures"], "Frozen selected class exposure total differs")
    peak_reserved = max(row["training"]["peak_reserved_bytes"] for row in steps)
    require(peak_reserved == done["peak_reserved_bytes"], "Peak reserved CUDA memory differs")
    return {
        "first": steps[0]["training"], "last": steps[-1]["training"], "checked_updates": len(steps),
        "amp_skips": 0, "active_updates": sum(row["decoder_active"] for row in steps),
        "loss": {key: stats([row["training"][key] for row in steps]) for key in LOSS},
        "gradient_l2": {phase: {name: stats([row["training"][phase][name] for row in steps])
                               for name in steps[0]["training"][phase]} for phase in ("preclip", "postclip")},
        "peak_reserved_bytes": peak_reserved,
        "peak_allocated_bytes": max(row["training"]["peak_allocated_bytes"] for row in steps),
        "train_step_seconds": stats([row["training"]["seconds"] for row in steps]),
        "selected_class_exposures": dict(zip(AUX_CLASSES, exposure, strict=True)),
        "conv_fp32": {branch: {"calls": len(rows), "min": min(r["min"] for r in rows),
                              "max": max(r["max"] for r in rows),
                              "outside_fp16_elements": sum(r["outside_fp16_range"] for r in rows),
                              "calls_with_outside_fp16_elements": sum(r["outside_fp16_range"] > 0 for r in rows)}
                      for branch, rows in ranges.items() if rows},
    }


def validate(arm, epochs, done):
    require([row["epoch"] for row in epochs] == list(EPOCHS), "Epochs are missing or out of order")
    require(tuple(row["epoch"] for row in epochs if row.get("val")) == VAL_EPOCHS, "VAL schedule differs")
    require(epochs[-1]["checkpoint"] == done["checkpoint"] and epochs[-1]["val"] == done["last_val"]
            and epochs[-1]["checkpoint_full_state"] == done["checkpoint_full_state"], "E200 closure identity differs")
    metrics, best, evaluators, val_files = [], {}, set(), set()
    for row in epochs:
        epoch = row["epoch"]
        checkpoint = row["checkpoint"]
        require(row["step"] == checkpoint["step"] == 21 * epoch and checkpoint["epoch"] == epoch,
                f"E{epoch} checkpoint cursor differs")
        if epoch not in VAL_EPOCHS:
            continue
        jobs = row["val"]
        require(set(jobs) == set(JOBS) and done["scheduled_checkpoints"][str(epoch)] == checkpoint,
                f"E{epoch} evaluation set or checkpoint differs")
        boundary = read(arm / "val" / f"epoch_{epoch:03d}.json")
        require(boundary == {"epoch": epoch, "checkpoint_sha256": checkpoint["sha256"], "split": "VAL", "jobs": jobs},
                f"E{epoch} VAL boundary differs")
        for job in JOBS:
            role, mode = job.split("_")
            suffix = f"{epoch:03d}_{job}.json"
            ref = jobs[job]
            path = arm / "val" / f"validation_{suffix}"
            require(ref["file"] == f"val/validation_{suffix}" and path.stat().st_size == ref["bytes"]
                    and sha256(path) == ref["sha256"], f"{suffix} VAL receipt file differs")
            record = read(path)
            binding, evaluation = record["binding"], record["evaluation"]
            expected = {**done["bindings"], "epoch": epoch, "step": row["step"], "split": "VAL", "role": role,
                        "mode": mode, "checkpoint_sha256": checkpoint["sha256"],
                        "evaluation_state_sha256": checkpoint["role_state_sha256"][role],
                        "evaluator_sha256": digest(record["evaluator"]), "val_files_sha256": binding["val_files_sha256"]}
            require(binding == expected == read(arm / "val" / f"begin_{suffix}")
                    and digest(evaluation) == record["evaluation_sha256"], f"{suffix} VAL job binding differs")
            require(evaluation["images"] == 154 and evaluation["instances"] == 296
                    and tuple(c["class"] for c in evaluation["per_class"]) == VAL_CLASSES
                    and all(math.isfinite(evaluation[key]) for key in METRICS), f"{suffix} VAL population or metrics differ")
            evaluators.add(binding["evaluator_sha256"])
            val_files.add(binding["val_files_sha256"])
            metrics.append({"epoch": epoch, "job": job, "checkpoint_sha256": checkpoint["sha256"],
                            "receipt_sha256": ref["sha256"], **evaluation})
            if mode == "STANDARD":
                fitness = evaluation["box_map"] + evaluation["mask_map"]
                if role not in best or fitness >= best[role]["fitness"]:
                    best[role] = dict(epoch=epoch, checkpoint=checkpoint, val_receipt=ref, fitness=fitness)
    require(best == done["best_repair_window"] and len(metrics) == 24 and len(evaluators) == len(val_files) == 1,
            "Best checkpoint, VAL result count or evaluator identity differs")
    return metrics, best, evaluators.pop(), val_files.pop()


def summarize(arm):
    done = read(arm / "DONE.json")
    require(done["status"] == "PASS_E200" and done["new_updates"] == 609 and done["effective_updates"] == 4200
            and done["val_passes"] == 24 and done["TEST"] == done["amp_skips"] == 0
            and done["original_pilot_status"] == "HOLD", "E200 completion gate differs")
    steps, epochs = (ledger(arm, name, done) for name in ("steps", "epochs"))
    train = train_summary(steps, done)
    metrics, best, evaluator, val_files = validate(arm, epochs, done)
    timing = {
        "started_at": done["started_at"], "finished_at": done["finished_at"],
        "wall_seconds": (datetime.fromisoformat(done["finished_at"]) - datetime.fromisoformat(done["started_at"])).total_seconds(),
        "final_process_seconds": done["seconds"],
        "epoch_seconds_total": sum(row["seconds"] for row in epochs),
        "formal_val_seconds_total": sum(row.get("val_seconds", 0) for row in epochs),
        "train_step_seconds_total": sum(row["training"]["seconds"] for row in steps),
    }
    return {"closure": done, "done_sha256": sha256(arm / "DONE.json"), "training": train,
            "evaluator_sha256": evaluator, "val_files_sha256": val_files, "val": metrics,
            "best_standard_repair_window": best, "last": [row for row in metrics if row["epoch"] == 200],
            "timing": timing}


def markdown(report):
    result, train = report["closure"], report["training"]
    timing = report["timing"]
    lines = ["# PCSS-AN Proto.cv2 局部 FP32 修复续训", "",
             f"E172/3592 至 E200/4200 完成 {result['new_updates']} 次更新和 {result['val_passes']} 个正式 VAL Pass。"
             f"AMP Skip={result['amp_skips']}，TEST={result['TEST']}，原 Pilot-AN 继续 HOLD。", "",
             f"峰值 CUDA allocated {train['peak_allocated_bytes'] / 2**30:.3f} GiB，"
             f"reserved {train['peak_reserved_bytes'] / 2**30:.3f} GiB。"
             f"从首次启动到完成共 {timing['wall_seconds'] / 3600:.3f} 小时，"
             f"单次更新平均 {train['train_step_seconds']['mean']:.3f} 秒。", "",
             "| Epoch | Pass | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 | Box P | Box R | Mask P | Mask R | Box TP/FP/FN | Mask TP/FP/FN |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    if "engineering_restart_after_accepted_step" in result:
        step = result["engineering_restart_after_accepted_step"]
        lines[6:6] = [f"Update{step} 已提交后发生工程重启，最终进程用时 "
                      f"{timing['final_process_seconds'] / 3600:.3f} 小时。", ""]
    for row in report["val"]:
        fixed = row["fixed_counts"]["overall"]
        counts = ["/".join(str(fixed[f"{kind}_{key}"]) for key in ("tp", "fp", "fn")) for kind in ("box", "mask")]
        columns = [str(row["epoch"]), row["job"], *(f"{row[k]:.6f}" for k in METRICS), *counts]
        lines.append("| " + " | ".join(columns) + " |")
    lines += ["", "表中 P/R 为该 Pass 的原生指标。TP/FP/FN 来自同次 Pass 的固定计数。",
              "", "## 修复续训窗口 Best", ""]
    for role, row in report["best_standard_repair_window"].items():
        lines.append(f"- {role} E{row['epoch']}，Standard Box AP50–95 + Mask AP50–95 = {row['fitness']:.6f}。")
    lines += ["", "## E200 七类 AP", "", "| Pass | 类别 | Box AP50 | Box AP50–95 | Mask AP50 | Mask AP50–95 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in report["last"]:
        for cls in row["per_class"]:
            keys = ("box_ap50", "box_ap50_95", "mask_ap50", "mask_ap50_95")
            numbers = " | ".join(f"{cls[key]:.6f}" for key in keys)
            lines.append(f"| {row['job']} | {cls['class']} | {numbers} |")
    lines += ["", "## 文件身份", "", f"- E200 Checkpoint SHA256 `{result['checkpoint']['sha256']}`",
              f"- Steps SHA256 `{result['steps_sha256']}`", f"- Epochs SHA256 `{result['epochs_sha256']}`",
              f"- DONE SHA256 `{report['done_sha256']}`", f"- Evaluator SHA256 `{report['evaluator_sha256']}`",
              f"- VAL population SHA256 `{report['val_files_sha256']}`", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path, help="Local run/pilot_an with ledgers and VAL receipts")
    parser.add_argument("--output", type=Path, help="Write full JSON instead of stdout")
    parser.add_argument("--markdown", type=Path, help="Also write a concise Markdown report")
    args = parser.parse_args()
    report = summarize(args.arm)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.markdown:
        args.markdown.write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
