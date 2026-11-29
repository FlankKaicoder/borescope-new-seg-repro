"""Analyze paired, zero-update PCSS TRAIN VJP records without importing Torch.

The raw receipt must contain one `metrics` mapping per case, with common J1
main norms for both PCSS arms. Candidate values use the prior EXP18 envelope
only as an exploratory reference. This command cannot release a training run.
"""

import argparse
from bisect import bisect_left, bisect_right
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import struct


ARMS = ("PCSS-Aonly", "PCSS-Pair")
DOMAINS = ("backbone", "neck")
OPTIONAL_DIAGNOSTIC_DOMAINS = ("neck16", "proto_cv2")
FOREGROUND_CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "corrosion")
REFERENCE_SOURCES = (
    "docs/exp18/EXP18_AMP_LAMBDA_HANDOFF.md",
    "tools/exp18/lambda_profile.py",
    "tools/exp18/lambda_candidate.py",
    "docs/exp15/EXP15_JB_HANDOFF.md",
)
HISTORICAL_MEDIAN_MIN = Fraction("0.01")
HISTORICAL_MEDIAN_MAX = Fraction("0.03")
HISTORICAL_POINTWISE_MAX = Fraction("0.10")
HISTORICAL_NOMINAL = 0.02


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nonnegative_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _fresh(case):
    """Fresh weights participate only in the single-case norm cap."""
    if "state_position" in case:
        position = case["state_position"]
        if not isinstance(position, int) or isinstance(position, bool) or position < 0:
            raise ValueError("state_position must be a nonnegative integer")
        return position == 0
    label = case["state"].lower().replace("-", "_")
    return label in ("fresh", "fresh_coco", "coco", "e0", "j1_e0", "init", "initial", "initialization")


def _rows(raw):
    if raw.get("split", "").upper() != "TRAIN":
        raise ValueError("Expected an explicitly identified TRAIN-only receipt")
    execution = raw.get("execution_counts", {})
    for event in ("optimizer_steps", "VAL", "TEST"):
        if type(execution.get(event)) is not int or execution[event] != 0:
            raise ValueError(f"Expected an explicit integer zero for {event}")
    if execution.get("training_epochs", 0) != 0:
        raise ValueError("Expected a zero-training receipt")
    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected at least one paired calibration case")
    seen_ids, seen_groups, kind_by_state, batches_by_state = set(), set(), {}, {}
    rows = []
    for case in cases:
        case_id, state, batch = case["case_id"], case["state"], case["batch_sha256"]
        if not (isinstance(case_id, str) and case_id and isinstance(state, str) and state):
            raise ValueError("Explicit case and model state identities are required")
        if not isinstance(batch, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", batch):
            raise ValueError(f"Missing batch SHA-256 for {case_id}")
        batch = batch.lower()
        if case_id in seen_ids or (state, batch) in seen_groups:
            raise ValueError(f"Duplicate calibration case: {case_id}")
        seen_ids.add(case_id)
        seen_groups.add((state, batch))
        batches_by_state.setdefault(state, set()).add(batch)
        fresh = _fresh(case)
        if kind_by_state.setdefault(state, fresh) != fresh:
            raise ValueError(f"Incompatible fresh/historical role for {state}")
        metrics = case.get("metrics", {})
        if set(metrics) != set(ARMS):
            raise ValueError(f"Both PCSS arms are required in {case_id}")
        domains = list(DOMAINS)
        for domain in OPTIONAL_DIAGNOSTIC_DOMAINS:
            present = sum(domain in metrics[arm] for arm in ARMS)
            if present == len(ARMS):
                domains.append(domain)
            elif present:
                raise ValueError(f"Unmatched optional domain {domain} in {case_id}")
        for domain in domains:
            paired = [metrics[arm][domain] for arm in ARMS]
            if paired[0]["main_norm"] != paired[1]["main_norm"]:
                raise ValueError(f"Common J1 main norm differs by arm in {case_id}/{domain}")
            for arm, values in zip(ARMS, paired):
                main, auxiliary = values["main_norm"], values["aux_norm"]
                if not (_nonnegative_number(main) and _nonnegative_number(auxiliary)):
                    raise ValueError(f"Nonfinite/negative norm in {case_id}/{arm}/{domain}")
                cosine = values.get("cosine")
                if cosine is not None and (isinstance(cosine, bool) or not isinstance(cosine, (int, float))
                                           or not math.isfinite(cosine) or abs(cosine) > 1 + 1e-10):
                    raise ValueError(f"Invalid cosine in {case_id}/{arm}/{domain}")
                ratio = auxiliary / main if main else None
                if ratio is not None and not math.isfinite(ratio):
                    raise ValueError(f"Nonfinite auxiliary/main ratio in {case_id}/{arm}/{domain}")
                rows.append({"case_id": case_id, "state": state, "state_position": case.get("state_position"),
                             "fresh": fresh, "batch_id": case.get("batch_id"), "batch_sha256": batch,
                             "arm": arm, "domain": domain, "main_norm": main, "aux_norm": auxiliary,
                             "cosine": cosine, "q_unweighted": ratio})
    if len({frozenset(batches) for batches in batches_by_state.values()}) != 1:
        raise ValueError("All model states must use the same fixed TRAIN batches")
    decoder_hashes = {case.get("decoder_initial_sha256") for case in cases}
    if len(decoder_hashes) != 1:
        raise ValueError("Calibration cases must share one decoder initialization")
    return rows


def _float32_from_bits(bits):
    return struct.unpack("!f", struct.pack("!I", bits))[0]


def _bound_witness(row):
    return {key: row[key] for key in ("case_id", "state", "batch_sha256", "arm", "domain")}


def historical_reference(rows):
    """Apply EXP18-like inequalities as descriptive PCSS reference conditions."""
    lower, upper, issues, blocks = [], [], [], {}
    for row in rows:
        state, arm, domain = row["state"], row["arm"], row["domain"]
        q = row["q_unweighted"]
        if domain not in DOMAINS:
            continue
        if not row["main_norm"] and (domain == "backbone" or row["aux_norm"] > 0):
            issues.append({"reason": "ZERO_MAIN_GRADIENT", **_bound_witness(row)})
        if q:
            upper.append((HISTORICAL_POINTWISE_MAX / Fraction(q),
                          {"condition": "pointwise_cap", **_bound_witness(row)}))
        if not row["fresh"] and domain == "backbone":
            blocks.setdefault((state, arm), []).append(q)

    state_medians = []
    for (state, arm), values in blocks.items():
        ratio = median(values) if all(value is not None for value in values) else None
        state_row = {"state": state, "arm": arm, "batches": len(values), "backbone_median_q": ratio}
        state_medians.append(state_row)
        if not ratio:
            issues.append({"reason": "MISSING_OR_ZERO_HISTORICAL_BACKBONE_MEDIAN", **state_row})
            continue
        witness = {"condition": "historical_median_band", "domain": "backbone", **state_row}
        lower.append((HISTORICAL_MEDIAN_MIN / Fraction(ratio), witness))
        upper.append((HISTORICAL_MEDIAN_MAX / Fraction(ratio), witness))

    if not blocks:
        issues.append({"reason": "NO_HISTORICAL_J1_CASES_FOR_MEDIAN_BAND"})
    if not lower or not upper or issues:
        return {"status": "NO_EXPLORATORY_CANDIDATE", "exploratory_common_lambda": None,
                "historical_backbone_medians": state_medians, "hold_reasons": issues}

    lo, lo_at = max(lower, key=lambda item: item[0])
    hi, hi_at = min(upper, key=lambda item: item[0])
    reference = {"historical_backbone_medians": state_medians,
                 "interval": {"lower": float(lo), "upper": float(hi), "lower_at": lo_at, "upper_at": hi_at}}
    if lo > hi:
        return {**reference, "status": "NO_EXPLORATORY_CANDIDATE", "exploratory_common_lambda": None,
                "hold_reasons": [{"reason": "NO_COMMON_HISTORICAL_REFERENCE_INTERVAL"}]}

    positive_fp32_bits = range(1, 0x7f800000)
    lower_bits = bisect_left(positive_fp32_bits, lo, key=_float32_from_bits)
    upper_bits = bisect_right(positive_fp32_bits, hi, key=_float32_from_bits) - 1
    if lower_bits > upper_bits:
        return {**reference, "status": "NO_EXPLORATORY_CANDIDATE", "exploratory_common_lambda": None,
                "hold_reasons": [{"reason": "NO_POSITIVE_FP32_IN_REFERENCE_INTERVAL"}]}

    lo_fp32 = _float32_from_bits(positive_fp32_bits[lower_bits])
    hi_fp32 = _float32_from_bits(positive_fp32_bits[upper_bits])
    median_log_q = math.fsum(math.log(row["backbone_median_q"]) for row in state_medians) / len(state_medians)
    nominal_log = math.log(HISTORICAL_NOMINAL) - median_log_q
    clipped_nominal = math.exp(min(max(nominal_log, math.log(lo_fp32)), math.log(hi_fp32)))
    packed = struct.pack("!f", min(max(clipped_nominal, lo_fp32), hi_fp32))
    candidate = struct.unpack("!f", packed)[0]
    if any(bound > Fraction(candidate) for bound, _ in lower) or any(Fraction(candidate) > bound for bound, _ in upper):
        raise ArithmeticError("FP32 rounding unexpectedly violated the reference interval")
    return {**reference, "status": "EXPLORATORY_HISTORICAL_REFERENCE_CANDIDATE_PENDING_REVIEW",
            "exploratory_common_lambda": candidate, "candidate_fp32_bits": packed.hex(),
            "unclipped_nominal_log": nominal_log, "positive_fp32_interval": [lo_fp32, hi_fp32], "hold_reasons": []}


def reference_tradeoff_only(result, rows):
    """Quantify the incompatible reference bands without selecting a pilot coefficient."""
    if not any(reason["reason"] == "NO_COMMON_HISTORICAL_REFERENCE_INTERVAL" for reason in result["hold_reasons"]):
        return None
    medians = result["historical_backbone_medians"]
    lower = max(HISTORICAL_MEDIAN_MIN / Fraction(row["backbone_median_q"]) for row in medians)
    upper = min(HISTORICAL_MEDIAN_MAX / Fraction(row["backbone_median_q"]) for row in medians)
    primary_rows = [row for row in rows if row["domain"] in DOMAINS and row["q_unweighted"]]
    cap_witness = max(primary_rows, key=lambda row: row["q_unweighted"])
    pointwise_cap = HISTORICAL_POINTWISE_MAX / Fraction(cap_witness["q_unweighted"])
    midpoint = math.sqrt(float(lower * upper))
    coefficient = min(midpoint, float(pointwise_cap))
    if Fraction(coefficient) > pointwise_cap:
        coefficient = math.nextafter(coefficient, 0.0)
    if not coefficient > 0:
        return None

    weighted_medians = []
    for row in medians:
        q = row["backbone_median_q"]
        weighted = Fraction(coefficient) * Fraction(q)
        band = "below" if weighted < HISTORICAL_MEDIAN_MIN else "above" if weighted > HISTORICAL_MEDIAN_MAX else "inside"
        weighted_medians.append({"state": row["state"], "arm": row["arm"], "weighted_median": float(weighted), "band": band})
    maxima = []
    for arm in ARMS:
        for domain in DOMAINS + OPTIONAL_DIAGNOSTIC_DOMAINS:
            eligible = [row for row in rows if row["arm"] == arm and row["domain"] == domain and row["q_unweighted"] is not None]
            if eligible:
                witness = max(eligible, key=lambda row: row["q_unweighted"])
                maxima.append({**_bound_witness(witness), "weighted_ratio": coefficient * witness["q_unweighted"],
                               "pointwise_cap_applies": domain in DOMAINS})

    worst_factor = max(float(lower) / coefficient, coefficient / float(upper), 1.0)
    return {"lambda": coefficient, "purpose": "Quantify incompatible historical reference bands only", "pilot_candidate": False,
            "unconstrained_geometric_midpoint": midpoint, "capped": coefficient < midpoint,
            "historical_median_lower": float(lower), "historical_median_upper": float(upper),
            "worst_median_bound_violation_factor": worst_factor,
            "pointwise_cap_lambda": float(pointwise_cap), "pointwise_cap_witness": _bound_witness(cap_witness),
            "weighted_backbone_medians": weighted_medians, "weighted_pointwise_maxima": maxima}


def analyze(raw, source_sha, historical_sha):
    rows = _rows(raw)
    result = historical_reference(rows)
    coefficient = result["exploratory_common_lambda"]
    tradeoff = reference_tradeoff_only(result, rows)
    for row in rows:
        ratio = row["q_unweighted"]
        row["weighted_ratio_at_exploratory_lambda"] = coefficient * ratio if coefficient is not None and ratio is not None else None
        row["weighted_ratio_at_reference_tradeoff"] = tradeoff["lambda"] * ratio if tradeoff is not None and ratio is not None else None
    for row in result["historical_backbone_medians"]:
        ratio = row["backbone_median_q"]
        row["weighted_median_at_exploratory_lambda"] = coefficient * ratio if coefficient is not None and ratio is not None else None
    pointwise_maxima = []
    for arm in ARMS:
        for domain in DOMAINS:
            eligible = [row for row in rows if row["arm"] == arm and row["domain"] == domain and row["q_unweighted"] is not None]
            if eligible:
                witness = max(eligible, key=lambda row: row["q_unweighted"])
                pointwise_maxima.append({**_bound_witness(witness), "q_unweighted": witness["q_unweighted"],
                                         "weighted_ratio_at_exploratory_lambda": witness["weighted_ratio_at_exploratory_lambda"]})
    measured_domains = {row["domain"] for row in rows}
    counts_by_batch = {}
    for case in raw["cases"]:
        evidence = case.get("packet_evidence", {})
        counts = evidence.get("decoder_class_counts")
        if counts is not None:
            batch = case["batch_sha256"].lower()
            if counts_by_batch.setdefault(batch, counts) != counts:
                raise ValueError("Fixed TRAIN batch class counts changed across model states")
    counts_by_class = None
    if len(counts_by_batch) == len({row["batch_sha256"] for row in rows}):
        counts_by_class = {name: sum(counts.get(str(index), 0) for counts in counts_by_batch.values())
                           for index, name in enumerate(FOREGROUND_CLASSES, start=1)}
    return {"schema": "PCSS_V04_TRAIN_LAMBDA_OFFLINE_V1", "raw_receipt_sha256": source_sha,
            "historical_reference_source_sha256": historical_sha, "split": "TRAIN", "execution_counts": raw["execution_counts"],
            "gradient_ratio": "L2(unweighted auxiliary) / L2(YOLO + 8·SupCon), common named pre-clip parameters",
            "primary_domains": {"backbone": "native layers 0–10", "neck": "native layers 11–16"},
            "diagnostic_only_domains": sorted(measured_domains - set(DOMAINS)), "case_count": len(raw["cases"]),
            "distinct_fixed_batches": len({row["batch_sha256"] for row in rows}),
            "historical_state_count": len({row["state"] for row in rows if not row["fresh"]}),
            "selected_pairs_by_foreground_class_across_unique_batches": counts_by_class,
            "reference_band": {"historical_backbone_median": [0.01, 0.03], "pointwise_backbone_and_neck_cap": 0.10,
                               "nominal_backbone_median": HISTORICAL_NOMINAL, "fresh_in_pointwise_cap_only": True},
            "reference_result": result, "reference_tradeoff_only": tradeoff, "pointwise_maxima": pointwise_maxima, "formal_lambda": None,
            "training_authorized": False, "rows": rows}


def _number(value):
    return "—" if value is None else f"{value:.7g}"


def _percent(value):
    return "—" if value is None else f"{100 * value:.4g}%"


def render_report(report):
    result = report["reference_result"]
    value = result["exploratory_common_lambda"]
    lines = [
        "# PCSS v0.4 TRAIN 梯度与共同 λ 参考", "",
        f"离线复算覆盖 {report['case_count']} 个配对用例、{report['distinct_fixed_batches']} 个不同固定 TRAIN Batch 和 "
        f"{report['historical_state_count']} 个历史 J1 状态。正式 λ 保持未定，训练授权状态保持待审计。", "",
        "每例将同一 J1 主项 `YOLO + 8·SupCon` 对同一组命名参数的裁剪前 L2 范数作为分母。两个 PCSS 臂分别使用未乘 λ 的辅助梯度。"
        "Backbone 为原生 0–10 层，Neck 为 11–16 层。Neck16 和 Proto.cv2 若有记录，仅用于诊断。余弦衡量夹角，候选 λ 使用范数比。", "",
        "EXP18 的历史工程参照要求每个历史状态和实验臂的 Backbone 比值中位数落在 1%–3%，并将所有 Backbone/Neck 用例限制在 10% 以内。"
        "Fresh 只受单例上限约束。参考值以 2% 除以历史中位数的几何平均，再投影到共同区间并选取区间内的 FP32 值。"
        "EXP18 采用四状态六批，辅助目标与 PCSS 不同。本报告用这些数值展示固定批次在历史尺度下的敏感性。"
        "固定批次与历史 J1 状态仅覆盖标定测点，训练中的长期梯度分布和分割收益仍待后续实验验证。", "",
    ]
    counts = report["selected_pairs_by_foreground_class_across_unique_batches"]
    if counts is not None:
        summary = "、".join(f"{name} {count} 例" for name, count in counts.items())
        lines.extend([f"对固定批次跨权重状态去重后，选中配对共 {sum(counts.values())} 例，分别为 {summary}。"
                      "这些计数界定类别覆盖。梯度按整批测量，未分离每个类别的贡献。", ""])
    if value is None:
        reasons = ", ".join(sorted({item["reason"] for item in result["hold_reasons"]}))
        lines.extend([f"**当前记录无法产生共同探索候选。** 条件诊断为 `{reasons}`。", ""])
        if "interval" in result:
            interval = result["interval"]
            lines.extend([f"历史参照约束给出下界 `{interval['lower']:.9g}`、上界 `{interval['upper']:.9g}`。"
                          "JSON 记录了形成上下界的状态、实验臂及用例。", ""])
    else:
        interval = result["interval"]
        lines.extend([f"**共同探索候选 λ 为 `{value!r}`。** 历史参考区间为 "
                      f"`[{interval['lower']:.9g}, {interval['upper']:.9g}]`。区间仅对应本表的实测输入与历史参考条件。", ""])
    lines.extend(["| 状态 | 臂 | 批数 | Backbone 未乘 λ 中位数 | 探索候选下中位数 |",
                  "|---|---|---:|---:|---:|"])
    for row in result["historical_backbone_medians"]:
        lines.append(f"| {row['state']} | {row['arm']} | {row['batches']} | {_percent(row['backbone_median_q'])} | "
                     f"{_percent(row['weighted_median_at_exploratory_lambda'])} |")
    lines.extend(["", "| 臂 | 域 | 最大值用例 | 未乘 λ 的最大比值 | 探索候选下最大比值 |",
                  "|---|---|---|---:|---:|"])
    for row in report["pointwise_maxima"]:
        lines.append(f"| {row['arm']} | {row['domain']} | {row['case_id']} | {_percent(row['q_unweighted'])} | "
                     f"{_percent(row['weighted_ratio_at_exploratory_lambda'])} |")
    tradeoff = report["reference_tradeoff_only"]
    if tradeoff is not None:
        placement = "几何中点低于逐例上限，直接用于诊断。" if not tradeoff["capped"] else "几何中点超过逐例上限，诊断值投影至上限。"
        lines.extend(["", "## 历史尺度冲突的诊断值", "",
                      f"两条历史中位数边界在对数尺度上等距的几何中点为 `{tradeoff['unconstrained_geometric_midpoint']:.9g}`。"
                      f"Backbone/Neck 逐例 10% 上限允许的最大 λ 为 `{tradeoff['pointwise_cap_lambda']:.9g}`。{placement}", "",
                      f"共同诊断值 **λ={tradeoff['lambda']:.9g}** 对历史中位数界限的最大相对偏差为 "
                      f"`{tradeoff['worst_median_bound_violation_factor']:.6g}×`。"
                      "该值只用于量化历史尺度冲突，Pilot 仍保持 λ 未定。", "",
                      "| 状态 | 臂 | 诊断值下 Backbone 中位数 | 与 1%–3% 参照关系 |",
                      "|---|---|---:|---|"])
        labels = {"below": "低于 1%", "above": "高于 3%", "inside": "区间内"}
        for row in tradeoff["weighted_backbone_medians"]:
            lines.append(f"| {row['state']} | {row['arm']} | {_percent(row['weighted_median'])} | {labels[row['band']]} |")
        lines.extend(["", "| 臂 | 域 | 最大值用例 | 诊断值下最大逐例比值 | 10% 上限 |",
                      "|---|---|---|---:|---|"])
        for row in tradeoff["weighted_pointwise_maxima"]:
            applicability = "约束内" if row["pointwise_cap_applies"] else "诊断域"
            lines.append(f"| {row['arm']} | {row['domain']} | {row['case_id']} | {_percent(row['weighted_ratio'])} | {applicability} |")
    lines.extend(["", "## 逐例梯度", ""])
    lines.extend(["", "| 用例 | 臂 | 域 | J1 主梯度 L2 | PCSS 梯度 L2 | 余弦 | 未乘 λ 比值 | 探索候选下比值 |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for row in report["rows"]:
        lines.append(f"| {row['case_id']} | {row['arm']} | {row['domain']} | {_number(row['main_norm'])} | "
                     f"{_number(row['aux_norm'])} | {_number(row['cosine'])} | {_percent(row['q_unweighted'])} | "
                     f"{_percent(row['weighted_ratio_at_exploratory_lambda'])} |")
    lines.extend(["", "实测记录的优化器更新、VAL、TEST 均为 0。本离线脚本只读取梯度账本和历史参照文本。"
                  "批次身份、AMP 设置、计算流程和运行级断言请结合原始回执审计。", "",
                  f"原始回执 SHA-256 为 `{report['raw_receipt_sha256']}`。", "",
                  "[结构化复算](lambda_calibration.json) · [逐域 CSV](lambda_gradient_ratios.csv)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outputs = ("lambda_calibration.json", "lambda_gradient_ratios.csv", "LAMBDA_REPORT.md")
    if any((args.output / filename).exists() for filename in outputs):
        raise FileExistsError("Existing calibration outputs are immutable")
    raw_bytes = args.input.read_bytes()
    repository = Path(__file__).resolve().parents[2]
    historical_sha = {name: sha256(repository / name) for name in REFERENCE_SOURCES}
    report = analyze(json.loads(raw_bytes), hashlib.sha256(raw_bytes).hexdigest(), historical_sha)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / outputs[0]).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (args.output / outputs[1]).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["rows"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["rows"])
    with (args.output / outputs[2]).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render_report(report))
    print(json.dumps({"result": report["reference_result"], "formal_lambda": None}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
