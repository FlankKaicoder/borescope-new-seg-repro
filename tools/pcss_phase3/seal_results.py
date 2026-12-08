"""Seal Phase 3 reports and audit anchors from verified Windows archives."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

from .archive_arm import sha_file, write_json

SOURCE = Path(__file__).resolve().parents[2]
OUTPUT = SOURCE / "results/pcss_phase3/seed42_h200_20261208"
DOCS = SOURCE / "docs/pcss_phase3"
DATA_HASH = "fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22"
PHASE2 = "d39f6e12d4f3f262efba9440134d6415adbe9d28"
ARMS = ("j0", "c0", "c1", "c2", "c5")


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_sealed(folder):
    receipt = load(folder / "VERIFIED.json")
    index = load(folder / "INDEX_UPDATE.json")
    archive = folder / receipt["archive"]
    require(receipt["status"] == "VERIFIED" and index["status"] == "PUBLISHED"
            and index["sha256"] == receipt["sha256"] == sha_file(archive)
            and archive.stat().st_size == receipt["archive_bytes"], "Archive or index seal changed")
    return receipt


def append_section(path, body):
    original = path.read_bytes()
    title, sep, rest = original.partition(b"\n")
    require(sep and b"PCSS Phase 3" not in original[:1600], f"Unexpected project index: {path}")
    path.write_bytes(title + sep + b"\n" + body.encode("utf-8").rstrip() + b"\n" + rest)


def pct(value):
    return f"{float(value)*100:.2f}%" if value not in (None, "") else "—"


def table(report, leaf):
    with (report / leaf).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_docs(summary, comparison, accepted):
    primary = {(row["arm"], row["span"]): row for row in summary["primary_master_standard"]}
    j0 = summary["arm_status"]["j0"]
    hold = summary["arm_status"]["c5"]["status"] == "HOLD"
    header = [
        "# Phase 3 原生基线与同源配对消融结果",
        "",
        f'J0 提交 {j0["committed_epochs"]} 个 Epoch、{j0["committed_steps"]:,} 次有效更新、'
        f'{j0["val_passes"]} 份冻结 VAL。C5 {"在配对公平性核验后 HOLD" if hold else "状态见机器验收"}。'
        "C0–C2 使用已验收的 Phase 2 Seed42 回执。C2 仍为本轮进入时冻结的方法候选。",
        "",
        "## 核心对照",
        "",
        "| 臂 | E200 Box AP50–95 | E200 Mask AP50–95 | E175–E200 Mask AP50–95 | E200 六类 Mask AP | E200 实例加权 Mask AP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = primary[(arm, "E200_LAST")]
        late = primary[(arm, "E175_E200_MEAN")]
        values = (row.get("native_box_ap50_95"), row.get("native_mask_ap50_95"), late.get("native_mask_ap50_95"),
                  row.get("macro6_without_tip_curl_mask_ap50_95"), row.get("support_weighted_mask_ap50_95"))
        header.append("| " + " | ".join([arm.upper(), *map(pct, values)]) + " |")
    header.extend(["", "表中各列均为 MASTER Standard。六类宏均值排除 Tip curl，实例加权类别 AP 使用冻结 VAL 的 GT 实例数权重。"
                        "后期均值对 E175 至 E200 的六个计划评价点等权。"])
    if j0["status"] == "COMPLETE":
        m = "native_mask_ap50_95"
        j = primary["j0", "E200_LAST"][m]
        c0 = primary["c0", "E200_LAST"][m]
        c2 = primary["c2", "E200_LAST"][m]
        header.extend(["", f"在这一 Seed42 冻结 VAL 上，C0 相对 J0 为 **{(c0-j)*100:+.2f} pp**，"
                            f"C2 相对 J0 为 **{(c2-j)*100:+.2f} pp**。C5 没有正式端点，C2 与 Shuffled 的差值不可估计。"])
    header.extend([
        "", "## MASTER 和 EMA 的 Best 与 Last", "",
        "| 臂 | 角色 | Best Epoch | Best Box / Mask AP50–95 | Last Epoch | Last Box / Mask AP50–95 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    records = {(r["arm"], r["role"], r["endpoint"]): r for r in table(comparison, "val_best_and_last.csv")
               if r["mode"] == "STANDARD"}
    for arm in ARMS:
        for role in ("MASTER", "EMA"):
            best = records.get((arm, role, "BEST_STANDARD_FITNESS"), {})
            last = records.get((arm, role, "E200_LAST"), {})
            ap = lambda row: f'{pct(row.get("native_box_ap50_95"))} / {pct(row.get("native_mask_ap50_95"))}'
            header.append(f'| {arm.upper()} | {role} | {best.get("epoch","—")} | {ap(best)} | '
                          f'{last.get("epoch","—")} | {ap(last)} |')
    header.extend([
        "", "每个角色用同一 Standard 检查点的 Box 加 Mask AP50–95 选择 Best，平分取较晚 Epoch。"
            "CSV 还包含 Best 和 Last 对应的 Fixed 结果、检查点与评价 SHA256。",
        "", "## 逐类与训练开销", "",
        "对照文件包含完整四口径主指标、七类 AP、Burn 与 corrosion、固定阈值 TP/FP/FN、"
        "尺度召回，以及本轮可用的逐步 Loss、LR、耗时与显存。原始账本保存在 Windows 完整归档。",
        "",
        "[机器验收](../../results/pcss_phase3/seed42_h200_20261208/FINAL_ACCEPTANCE.json) · "
        "[对照结果与图表](../../results/pcss_phase3/seed42_h200_20261208/comparison/) · "
        "[C5 配对公平性审计](PHASE3_SHUFFLED_AUDIT.md)",
    ])
    docs = DOCS / "PHASE3_RESULTS.md"
    with docs.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(header) + "\n")
    body = [
        "# Phase 3 科研审计交接", '',
        f'Phase 2 审计基线为 \x60{PHASE2}\x60。'
        f'J0 训练来自独立部署提交 \x60{accepted["j0_code_commit"]}\x60。'
        f'对照报告源码提交为 \x60{accepted["report_code_commit"]}\x60。',
        '',
        f'J0 正式阶段为 {j0["status"]}，保留 {accepted["formal_j0"]["checkpoint_pt_members"]} 份完整检查点。'
        f'已提交 {j0["committed_steps"]:,} 次有效更新、{j0["val_passes"]} 份正式 VAL。'
        'J0 从 Fresh COCO 运行原生 YOLO11n-seg，TRAIN 回放、原生 AdamW 组、'
        'Proto.cv2 局部 FP32 和评价身份已按 C2 核验。',
        '',
        'C5 HOLD。所有候选准备及其精确覆盖、Valid 和几何差异仍可复核。'
        '当前没有 C5 模型更新、验证指标或 C2 对 Shuffled 的训练效果估计。',
        '',
        '完整 Windows 归档位于 \x60E:\\autodlwenjian\\exp18\\pcss-phase3-pair-ablation-20261208\x60。'
        'J0 Smoke 与正式臂、C5 只读数据审计和结果包逐成员验真，并登记总索引。'
        '服务器保留本次实验及历史资产。TEST 访问数为 0。当前等待独立科研审计。',
        '',
        '[冻结协议](PHASE3_PROTOCOL.md) · [结果](PHASE3_RESULTS.md) · '
        '[C5 审计](PHASE3_SHUFFLED_AUDIT.md) · '
        '[交付 SHA256](../../results/pcss_phase3/seed42_h200_20261208/SHA256SUMS)',
    ]
    with (DOCS / "PHASE3_HANDOFF.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(body) + "\n")


def publish_results(args):
    e = args.archive_root.resolve(strict=True)
    formal_dir, report_dir = e / args.formal, e / args.report
    formal = require_sealed(formal_dir)
    smoke = require_sealed(e / "smoke-j0")
    sealed_report = require_sealed(report_dir)
    report = report_dir / "extracted/results"
    summary = load(report / "summary.json")
    admission = OUTPUT / "shuffled/C5_ADMISSION.json"
    require(summary["c5_admission_sha256"] == sha_file(admission),
            "The terminal report bound another C5 admission")
    j0 = summary["arm_status"]["j0"]
    require(formal["arm"] == "j0" and formal["stage"] == "formal" and
            (j0["status"] != "COMPLETE" or (formal["checkpoint_pt_members"] == 41
             and j0["committed_steps"] == 4200 and j0["val_passes"] == 160)),
            "Formal report and archived checkpoint identity differ")
    output_report = OUTPUT / "comparison"
    output_report.mkdir(exist_ok=False)
    for line in (report / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        require(Path(name).name == name and sha_file(report / name) == sha, "Report filename or sha changed")
        shutil.copyfile(report / name, output_report / name)
    shutil.copyfile(report / "SHA256SUMS", output_report / "SHA256SUMS")

    proofs = OUTPUT / "evidence"
    proofs.mkdir(exist_ok=False)
    names = {"j0/START.json", f'j0/{formal["run_status"]}'}
    for r in table(report, "val_best_and_last.csv"):
        if r["arm"] == "j0":
            names.add("j0/" + r["val_receipt_file"])
    observed = set()
    with tarfile.open(formal_dir / formal["archive"], "r|gz") as archived:
        for i in archived:
            if i.name in names:
                filename = i.name.removeprefix("j0/").replace("/", "_")
                with (proofs / filename).open("xb") as sink, archived.extractfile(i) as src:
                    shutil.copyfileobj(src, sink)
                observed.add(i.name)
    require(observed == names, "Formal seal omitted a selected J0 audit anchor")
    for name in ("CONFIG.json", "SMOKE_PASS.json", "FORMAL_EXIT.json", "LAUNCH_END.txt"):
        shutil.copyfile(formal_dir / "run-controls" / name, proofs / name)
    report_source = load(report_dir / "extracted/DEPLOYMENT.json")
    start = load(proofs / "START.json")
    terminal = load(proofs / formal["run_status"])
    accepted = {
        "validation": "J0_COMPLETE_C5_HOLD" if j0["status"] == "COMPLETE" else "J0_HOLD_C5_HOLD",
        "phase2_commit": PHASE2, "j0_code_commit": start["code_commit"],
        "report_code_commit": report_source["commit"], "j0_start": start, "j0_terminal": terminal,
        "formal_j0": formal, "smoke_j0": smoke, "report": sealed_report,
        "c5_admission_sha256": sha_file(admission),
        "historical_scientific_control_acceptance_sha256": summary["source_phase2_acceptance_sha256"],
        "archive_root": e.as_posix(), "TEST": 0,
    }
    write_json(OUTPUT / "FINAL_ACCEPTANCE.json", accepted)
    write_docs(summary, output_report, accepted)
    topic = ("J0 E200 已完成" if j0["status"] == "COMPLETE" else "J0 已停止并保留 HOLD 现场") + "，C5 配对公平性 HOLD"
    entry = f'{topic}。J0 提交 {j0["committed_steps"]:,} 次有效更新与 {j0["val_passes"]} 份 VAL。'
    link = "[协议](pcss_phase3/PHASE3_PROTOCOL.md) · [结果](pcss_phase3/PHASE3_RESULTS.md) · [交接](pcss_phase3/PHASE3_HANDOFF.md)"
    append_section(SOURCE / "docs/PROJECT_STATE.md", f"## PCSS Phase 3 {topic}\n\n{entry} {link}\n")
    append_section(SOURCE / "docs/DECISION_LOG.md",
                   f"## PCSS Phase 3 · C2 冻结及 C5 配对准入\n\n"
                   f"用户确认 Phase 2 PASS 并冻结 C2 候选。{entry}等待独立科研审计。 {link}\n")
    append_section(SOURCE / "docs/experiment_index.md", f"- **PCSS Phase 3 原生基线与同源配对消融**。{entry} {link}\n")
    registry = SOURCE / "results/experiment_registry.csv"
    with registry.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["PCSS-V04-PHASE3-SEED42-H200-20261208", "Phase 3 native baseline and pair ablation",
                         accepted["validation"] + "_PENDING_CHATGPT_AUDIT", start["started_at"],
                         terminal.get("finished_at", terminal.get("recorded_at")), start["code_commit"],
                         "FROZEN_TRAIN_VAL_AND_ALIGNED_N", DATA_HASH, "tools/pcss_phase3/launch.sh",
                         OUTPUT.relative_to(SOURCE).as_posix(), entry + " C5 TRAIN and TEST access zero."])
    files = [*OUTPUT.rglob("*"), *DOCS.glob("*.md"), *sorted((SOURCE / "tools/pcss_phase3").glob("*.py")),
             SOURCE / "configs/pcss_phase3/phase3_seed42.json"]
    files.extend((SOURCE / "tools/pcss_phase3").glob("*.sh"))
    with (OUTPUT / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as handle:
        for file in sorted(p for p in files if p.is_file() and p != OUTPUT / "SHA256SUMS"):
            handle.write(f"{sha_file(file)}  {file.relative_to(SOURCE).as_posix()}\n")
    print(json.dumps({"status": accepted["validation"], "formal_checkpoints": formal["checkpoint_pt_members"],
                      "j0_committed": j0["committed_steps"], "j0_val": j0["val_passes"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--formal", default="formal-j0")
    parser.add_argument("--report", default="report")
    publish_results(parser.parse_args())
