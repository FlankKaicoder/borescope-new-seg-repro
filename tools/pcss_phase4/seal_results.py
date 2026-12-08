"""Publish Phase 4 statistics from the verified per-arm and report archives."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tarfile

from tools.pcss_phase3.archive_arm import sha_file, write_json

SOURCE = Path(__file__).resolve().parents[2]
DOCS = SOURCE / "docs/pcss_phase4"
OUTPUT = SOURCE / "results/pcss_phase4/seed142_h200_20261208"
DATA_SHA = "fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22"
ARMS = ("j0", "c0", "c1", "c2")
METRIC = "native_mask_ap50_95"
PHASE3 = "0d49856f7dd30bbe40599dd2ee2ae7cf9ebf2917"


def load(path):
    return json.loads(path.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sealed(folder):
    data = load(folder / "VERIFIED.json")
    indexed = load(folder / "INDEX_UPDATE.json")
    package = folder / data["archive"]
    require(data["status"] == "VERIFIED" and indexed["status"] == "PUBLISHED"
            and data["sha256"] == indexed["sha256"] == sha_file(package)
            and package.stat().st_size == data["archive_bytes"], f"Archive seal differs: {folder}")
    return data


def fmt(x, scale=1, signed=False):
    if x is None:
        return "—"
    return f"{scale*x:+.2f}" if signed else f"{scale*x:.2f}"


def add_md(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(content).rstrip() + "\n")


def prepend(path, content):
    raw = path.read_bytes()
    title, sep, rest = raw.partition(b"\n")
    require(bool(sep) and b"PCSS Phase 4" not in rest[:1000], f"Existing Phase 4 state in {path}")
    path.write_bytes(title + sep + b"\n" + content.rstrip().encode("utf-8") + b"\n" + rest)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def results(summary):
    status = summary["seed142"]
    primary = {(row["arm"], row["span"]): row for row in summary["primary_mask_ap"]}
    lines = [
        "# Phase 4 Seed142 跨随机种子验证结果",
        "",
        "以冻结 VAL 的 E200 MASTER Standard Mask AP50–95 为主指标。"
        "双种子均值和样本标准差仅在两个有效端点均存在时报告。",
        "",
        "| 臂 | Seed42 E200 | Seed142 E200 | 双种子均值 | 样本 SD | Seed42 后期均值 | Seed142 后期均值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        last = primary[arm, "E200_LAST"]
        late = primary[arm, "E175_E200_MEAN"]
        values = [last[k] for k in ("seed42", "seed142", "mean", "sample_sd")] + [late["seed42"], late["seed142"]]
        lines.append("| " + " | ".join([arm.upper(), *(fmt(x, 100) for x in values)]) + " |")
    lines += [
        "",
        "所有数值单位为 %。后期均值对 E175 至 E200 的六个计划点等权。",
        "",
        "## 同一种子内的配对增益",
        "",
        "| 主指标差值 | Seed42 | Seed142 | 双种子均值 | 样本 SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["primary_paired_mask_ap"]:
        if row["span"] == "E200_LAST":
            label = f'{row["arm"].upper()} − {row["reference_arm"].upper()}'
            values = [fmt(row[k], signed=k != "sample_sd") for k in ("seed42", "seed142", "mean", "sample_sd")]
            lines.append("| " + " | ".join([label, *values]) + " |")
    lines += [
        "",
        "配对差值单位为百分点，保留各种子的负收益。两个种子提供描述性重复性证据。",
        "",
        "## Seed142 执行与其他口径",
        "",
    ]
    for arm in ARMS:
        row = status[arm]
        lines.append(f'- {arm.upper()} {row["status"]}，{row["committed_updates"]:,} 次有效更新，'
                     f'{row["val_receipts"]} 份正式 VAL。')
    lines += [
        "",
        "MASTER 与 EMA 的 Best 分别使用同一检查点的 Standard Box AP50–95 加 Mask AP50–95，"
        "平分取较晚 Epoch。Last 指 E200。实例加权类别 AP 按 VAL GT 数量加权，六类敏感性排除 Tip curl。",
        "",
        "[Best／Last](../../results/pcss_phase4/seed142_h200_20261208/comparison/val_best_and_last.csv) · "
        "[逐类及固定阈值统计](../../results/pcss_phase4/seed142_h200_20261208/comparison/val_per_class_by_epoch.csv) · "
        "[尺度召回及训练曲线](../../results/pcss_phase4/seed142_h200_20261208/comparison/) · "
        "[机器验收](../../results/pcss_phase4/seed142_h200_20261208/FINAL_ACCEPTANCE.json)",
    ]
    add_md(DOCS / "PHASE4_RESULTS.md", lines)


def hydrate_formal(root, proof, arm, package_info, selected):
    if package_info["run_status"] == "WRAPPER_HOLD":
        return {"terminal": None}
    names = {f'{arm}/START.json', f'{arm}/{package_info["run_status"]}'}
    names.update(f'{arm}/{row["val_receipt_file"]}' for row in selected if row["arm"] == arm and row["seed"] == "142")
    found = {}
    with tarfile.open(root / package_info["archive"], "r|gz") as package:
        for item in package:
            if item.name in names:
                with package.extractfile(item) as handle:
                    data = handle.read()
                basename = item.name.replace("/", "_")
                (proof / basename).write_bytes(data)
                found[item.name] = json.loads(data)
    if package_info["run_status"] == "HOLD.json" and not any(name.endswith("START.json") for name in found):
        names.discard(f"{arm}/START.json")
    require(set(found) == names, f"An archived Seed142 evidence member is absent for {arm}")
    return {"start": found.get(f"{arm}/START.json"),
            "terminal": found[f'{arm}/{package_info["run_status"]}']}


def deliver(args):
    e = args.archive_root.resolve(strict=True)
    close = load(e / args.watch / "WATCH_CONCLUSION.json")
    report_dir = e / args.report
    report_seal = sealed(report_dir)
    report_deployment = load(report_dir / "extracted/DEPLOYMENT.json")
    require(report_seal["server_base"] == report_deployment["base"]
            and report_deployment["training_base"] == close["server_base"], "Report belongs to a different Phase 4 attempt")
    report = report_dir / "extracted/results"
    summary = load(report / "summary.json")
    require(summary["schema"] == "PCSS_PHASE4_TWO_SEED_REPORT_V1" and summary["verify_checkpoint_binaries"] is True,
            "Expected the independently verified terminal report")
    replay = load(args.replay_summary)
    initialization = load(args.initialization)
    controls = summary["seed142_controls_sha256"]
    require(controls["REPLAY_PASS.json"] == sha_file(args.replay_summary)
            and controls["INITIALIZATION_RECEIPT.json"] == sha_file(args.initialization), "Report preseal inputs differ")
    require(replay["status"] == "PASS" and replay["seed"] == 142 and replay["steps"] == 4200
            and summary["seed142_replay_vs_seed42"] == replay["seed42_comparison"],
            "Final report bound another or partial replay")
    proof = OUTPUT / "evidence"
    proof.mkdir(parents=True, exist_ok=False)
    comparison = OUTPUT / "comparison"
    comparison.mkdir()
    for line in (report / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, filename = line.split("  ", 1)
        require(Path(filename).name == filename and sha_file(report / filename) == h, "Report release hash differs")
        shutil.copyfile(report / filename, comparison / filename)
    shutil.copyfile(report / "SHA256SUMS", comparison / "SHA256SUMS")
    endpoints = read_csv(comparison / "val_best_and_last.csv")
    known = {}
    for arm in ARMS:
        dirs = {stage: e / values[arm] for stage, values in close["archives"].items() if arm in values}
        entry = {}
        for stage, folder in dirs.items():
            package = sealed(folder)
            require((package["arm"], package["stage"], package["server_base"]) == (arm, stage, close["server_base"]),
                    "Archive stage/arm binding differs")
            bundled = package["run_control_sha256"]
            for name, observed in controls.items():
                if name != "SMOKE_PASS.json" or stage == "formal" or name in bundled:
                    require(bundled.get(name) == observed == sha_file(folder / "run-controls" / name),
                            f"Archive and report controls differ: {arm}/{stage}/{name}")
            entry[stage] = {"folder": folder.name, **package}
            if stage == "formal":
                if summary["seed142"][arm]["status"] == "COMPLETE":
                    require(package["checkpoint_pt_members"] == 41 and package["run_status"] == "DONE.json",
                            "Completed Seed142 arm lacks its exact checkpoint package")
                wrapper = f"FORMAL_EXIT_{arm}.json"
                wrapper_path = folder / "run-controls" / wrapper
                terminal = close["terminal"][arm]
                inputs = summary["seed142"][arm]["input_sha256"]
                require(load(wrapper_path) == terminal
                        and sha_file(wrapper_path) == bundled[wrapper] == inputs[wrapper],
                        f"Archive, watcher, and report formal wrapper differ: {arm}")
                entry.update(hydrate_formal(folder, proof, arm, package, endpoints))
                if package["run_status"] != "WRAPPER_HOLD":
                    name = package["run_status"]
                    require(sha_file(proof / f"{arm}_{name}") == terminal["terminal_sha256"] == inputs[name],
                            f"Archive, watcher, and report formal terminal differ: {arm}")
                    if entry["start"]:
                        require(sha_file(proof / f"{arm}_START.json") == inputs["START.json"],
                                f"Archive and report formal START differ: {arm}")
        known[arm] = entry
    if summary["status"] == "COMPLETE":
        require(all(known[a]["terminal"]["effective_updates"] == 4200 and
                    known[a]["terminal"]["val_passes"] == 160 and
                    known[a]["terminal"]["TEST"] == known[a]["terminal"]["amp_skips"] == 0 for a in ARMS),
                "Formal complete outcome lacks final proof for all four arms")
    starts = [entry["start"] for entry in known.values() if entry.get("start")]
    codes = {item["code_commit"] for item in starts}
    require(len(codes) <= 1, "Training source changed across arms")
    audit = {
        "status": summary["status"], "phase3_gate": PHASE3, "training_code_commit": next(iter(codes), None),
        "report_code_commit": report_deployment["commit"],
        "training_server_base": close["server_base"],
        "archive_root": e.as_posix(), "seed142_replay_sha256": sha_file(args.replay_summary),
        "seed142_initialization_sha256": sha_file(args.initialization),
        "seed142_replay_vs_seed42": replay["seed42_comparison"], "selected_pair_exposures": replay["class_exposures"],
        "active_pair_exposures": replay["active_class_exposures"], "realized_matched_polygons": replay["matched_polygons"],
        "training_and_smoke": known, "report": report_seal, "TEST": 0,
    }
    write_json(OUTPUT / "FINAL_ACCEPTANCE.json", audit)
    write_json(proof / "INITIALIZATION_RECEIPT.json", initialization)
    write_json(proof / "REPLAY_SUMMARY.json", {key: replay[key] for key in
              ("seed", "matching_seed", "steps", "epochs", "native_counts", "seed42_comparison", "matched_polygons",
               "matched_polygons_by_class", "class_exposures", "active_class_exposures", "active_steps", "empty_steps")})
    results(summary)
    add_md(DOCS / "PHASE4_HANDOFF.md", [
        "# Phase 4 科研审计交接",
        "",
        f"Phase 3 的已审计基线提交为 \x60{PHASE3}\x60。"
        f"Seed142 正式训练源码为 \x60{audit['training_code_commit']}\x60，"
        f"双种子报告源码为 \x60{audit['report_code_commit']}\x60。",
        "",
        f"Seed142 真实独立回放共 {replay['steps']:,} 步，实际匹配 {replay['matched_polygons']} 个 Polygon。"
        "四臂按同一回放逐批校验。初始化预验绑定了本种子原生模型、SupCon 投影头和 PCSS Decoder；"
        "C1/C2 共享辅助曝光、类别权重及 Polygon 目标。",
        "",
        f"本轮状态为 {summary['status']}，Seed142 共 {summary['seed142_val_receipts']:,} 份正式 VAL 回执。"
        "报告同时复用 Seed42 的 J0、C0、C1、C2 验收证据。"
        "原始逐步日志、完整检查点及 VAL 全回执可从 Windows 逐臂流式归档恢复，"
        "总体归档索引保存包级与成员级哈希。C5 继续关闭。",
        "",
        f"完整归档 \x60{e}\x60。",
        "",
        "[协议](PHASE4_PROTOCOL.md) · [结果](PHASE4_RESULTS.md) · "
        "[机器验收和归档证据](../../results/pcss_phase4/seed142_h200_20261208/FINAL_ACCEPTANCE.json)",
    ])
    description = (f"Seed142 正式状态 {summary['status']}，本轮共提交 {summary['seed142_val_receipts']:,} 份 VAL。"
                   f"独立回放实测 {replay['matched_polygons']} 个匹配 Polygon。C2 仍为本轮的冻结候选，等待科研审计。")
    links = "[协议](pcss_phase4/PHASE4_PROTOCOL.md) · [结果](pcss_phase4/PHASE4_RESULTS.md) · [交接](pcss_phase4/PHASE4_HANDOFF.md)"
    prepend(SOURCE / "docs/PROJECT_STATE.md", f"## PCSS Phase 4 Seed142 跨随机种子验证\n\n{description} {links}\n")
    prepend(SOURCE / "docs/DECISION_LOG.md", f"## PCSS Phase 4 · 独立 Seed142 回放与四臂 H200\n\n{description} {links}\n")
    prepend(SOURCE / "docs/experiment_index.md", f"- **PCSS Phase 4 Seed142**。{description} {links}\n")
    with (SOURCE / "results/experiment_registry.csv").open("a",encoding="utf-8",newline="") as handle:
        csv.writer(handle,lineterminator="\n").writerow(["PCSS-V04-PHASE4-SEED142-H200-20261208",
            "Phase 4 Seed142 H200 cross-seed replication", summary["status"] + "_PENDING_CHATGPT_AUDIT",
            min((s["started_at"] for s in starts), default=None),
            max((row.get("finished_at","") for row in close["terminal"].values() if row), default=None),
            audit["training_code_commit"], "FROZEN_TRAIN_VAL_AND_ALIGNED_N", DATA_SHA, "tools/pcss_phase4/launch.sh",
            OUTPUT.relative_to(SOURCE).as_posix(),description])
    files = [*OUTPUT.rglob("*"), *DOCS.glob("*.md"), *(SOURCE/"tools/pcss_phase4").glob("*.py"),
             *(SOURCE/"tools/pcss_phase4").glob("*.sh"), SOURCE/"configs/pcss_phase4/phase4_seed142.json"]
    with (OUTPUT/"SHA256SUMS").open("x",encoding="utf-8",newline="\n") as handle:
        for file in sorted(p for p in files if p.is_file() and p != OUTPUT/"SHA256SUMS"):
            handle.write(f"{sha_file(file)}  {file.relative_to(SOURCE).as_posix()}\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root",type=Path,required=True)
    parser.add_argument("--replay-summary",type=Path,required=True)
    parser.add_argument("--initialization",type=Path,required=True)
    parser.add_argument("--report",default="report")
    parser.add_argument("--watch",default="watch")
    deliver(parser.parse_args())
