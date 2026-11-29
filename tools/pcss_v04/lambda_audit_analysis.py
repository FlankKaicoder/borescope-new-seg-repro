"""Offline PCSS Lambda audit of paired, zero-update TRAIN gradient receipts."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .train_calibration import historical_reference


ARMS = ("PCSS-Aonly", "PCSS-AN")
STATES = ("fresh", "e5", "e50")
ORIGINAL_BATCHES = {355, 932, 2064}
GLOBAL_DOMAINS = ("backbone", "neck")
LOCAL_DOMAINS = ("proto_cv2_weights", "proto_cv2_activation")
DOMAINS = (*GLOBAL_DOMAINS, "neck16", *LOCAL_DOMAINS)
HISTORICAL_TRADEOFF = 56.24900486134266
PRIMARY_POINTS = (24.0, HISTORICAL_TRADEOFF)
SENSITIVITY_POINTS = (0.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0, HISTORICAL_TRADEOFF, 64.0)
GLOBAL_ADVISORY_CAP = .10
LOCAL_ADVISORY_CAP = .50


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_metric(metric, key):
    for field in ("j_norm", "aonly_norm", "an_norm"):
        require(finite(metric[field]) and metric[field] >= 0, f"Invalid gradient norm {key}/{field}")
    for field, first, second in (("j_aonly_cosine", "j_norm", "aonly_norm"),
                                 ("j_an_cosine", "j_norm", "an_norm"),
                                 ("aonly_an_cosine", "aonly_norm", "an_norm")):
        value = metric[field]
        if metric[first] == 0 or metric[second] == 0:
            require(value is None, f"Cosine with zero norm must be null: {key}/{field}")
        else:
            require(finite(value) and abs(value) <= 1.0 + 1e-10, f"Invalid gradient cosine {key}/{field}")
    return metric


def read_matrix(raw):
    require(raw.get("split", "").upper() == "TRAIN", "Only explicit TRAIN receipts may be analyzed")
    for key in ("optimizer_steps", "VAL", "TEST"):
        value = raw.get("execution_counts", {}).get(key)
        require(type(value) is int and value == 0, f"Missing explicit zero {key}")
    cases = raw["cases"]
    require(len(cases) == 12, "Expected four fixed batches × three initialized states")
    batches = {case["batch_step"] for case in cases}
    require(len(batches - ORIGINAL_BATCHES) == 1 and ORIGINAL_BATCHES <= batches, "Fixed TRAIN batches differ")
    burn_step = (batches - ORIGINAL_BATCHES).pop()
    require(raw.get("burn_step", burn_step) == burn_step, "Burn batch metadata disagrees with fixed matrix")
    require({(case["state"], case["batch_step"]) for case in cases} == {(state, step) for state in STATES for step in batches},
            "Incomplete or duplicate TRAIN case matrix")
    decoder_hashes = {case.get("decoder_initial_sha256") for case in cases}
    require(len(decoder_hashes) == 1, "Fixed cases must share Decoder initialization")
    hashes = {}
    groups = []
    for case in cases:
        step, state = case["batch_step"], case["state"]
        identity = case.get("native_batch_sha256")
        if identity is not None:
            require(len(identity) == 64 and hashes.setdefault(step, identity) == identity,
                    f"Fixed batch evidence changed across weight states: {step}")
        metrics = case["metrics"]
        require(set(DOMAINS) <= set(metrics), f"Missing required domains: {state}/{step}")
        groups.append({"state": state, "batch_step": step, "scope": "batch", "full_batch_fraction": 1.,
                       "native_batch_sha256": identity,
                       "metrics": {domain: valid_metric(metrics[domain], f"{state}/{step}/{domain}") for domain in DOMAINS}})
        burn = case.get("burn") or {}
        if step == burn_step:
            count = burn["count"]
            require(type(count) is int and count > 0, f"Burn case has no eligible Burn ROI: {state}/{step}")
            valid = burn.get("valid_mixed_rois")
            require(valid is None or type(valid) is int and valid >= count, f"Invalid Burn batch fraction: {state}/{step}")
            burn_metrics = burn["metrics"]
            require(set(DOMAINS) <= set(burn_metrics), f"Missing Burn gradient domains: {state}/{step}")
            require(all(burn_metrics[d]["j_norm"] == metrics[d]["j_norm"] for d in DOMAINS),
                    "Burn contribution must share the same full-Batch32 J1 gradient")
            groups.append({"state": state, "batch_step": step, "scope": "burn_class", "burn_count": count,
                           "native_batch_sha256": identity,
                           "full_batch_fraction": count / valid if valid is not None else None,
                           "metrics": {domain: valid_metric(burn_metrics[domain], f"{state}/{step}/burn/{domain}") for domain in DOMAINS}})
    return burn_step, groups


def clip_cosine(value):
    return max(-1.0, min(1.0, value))


def joint_stats(j, auxiliary, cosine, coefficient):
    weighted_auxiliary = coefficient * auxiliary
    if j == 0.:
        return {"weighted_aux_ratio": None, "joint_norm": weighted_auxiliary, "joint_norm_ratio": None,
                "joint_to_j_degrees": None, "signed_parallel_ratio": None, "orthogonal_ratio": None}
    ratio = weighted_auxiliary / j
    cosine = 0. if cosine is None else clip_cosine(cosine)
    parallel = ratio * cosine
    orthogonal = ratio * math.sqrt(max(0.0, 1.0 - cosine * cosine))
    joint_ratio = math.hypot(1. + parallel, orthogonal)
    return {"weighted_aux_ratio": ratio, "joint_norm": j * joint_ratio, "joint_norm_ratio": joint_ratio,
            "joint_to_j_degrees": math.degrees(math.atan2(orthogonal, 1. + parallel)) if joint_ratio else None,
            "signed_parallel_ratio": parallel, "orthogonal_ratio": orthogonal}


def arm_difference(metric, coefficient, a_joint, an_joint):
    ga, gn = metric["aonly_norm"], metric["an_norm"]
    j = metric["j_norm"]
    c = metric["aonly_an_cosine"]
    c = 0. if c is None else clip_cosine(c)
    aux_difference = math.hypot(ga - gn, math.sqrt(2.0 * ga * gn * (1.0 - c)))
    joint_norm_product = a_joint["joint_norm"] * an_joint["joint_norm"]
    joint_arm_angle = None
    if joint_norm_product > 0.:
        # The cosine law with the actual measured auxiliary difference avoids forming new gradients.
        joint_difference = coefficient * aux_difference
        numerator = joint_difference * joint_difference - (a_joint["joint_norm"] - an_joint["joint_norm"]) ** 2
        joint_arm_angle = 2 * math.degrees(math.asin(math.sqrt(max(0., min(1., numerator / (4. * joint_norm_product))))))
    return {"aux_arm_difference_norm": aux_difference, "weighted_arm_difference_ratio": coefficient * aux_difference / j if j else None,
            "joint_arm_difference_degrees": joint_arm_angle}


def expand(group):
    for domain, metric in group["metrics"].items():
        yield {"state": group["state"], "batch_step": group["batch_step"], "scope": group["scope"],
               "domain": domain, "native_batch_sha256": group["native_batch_sha256"],
               "burn_count": group.get("burn_count"), "full_batch_fraction": group["full_batch_fraction"],
               **{key: metric[key] for key in ("j_norm", "aonly_norm", "an_norm", "j_aonly_cosine", "j_an_cosine", "aonly_an_cosine")}}


def state_reference(groups, *, burn_added):
    rows = []
    for group in groups:
        step, state = group["batch_step"], group["state"]
        if group["scope"] != "batch" or not burn_added and step not in ORIGINAL_BATCHES:
            continue
        for domain in GLOBAL_DOMAINS:
            row = group["metrics"][domain]
            for arm, key in (("PCSS-Aonly", "aonly_norm"), ("PCSS-Pair", "an_norm")):
                j, auxiliary = row["j_norm"], row[key]
                rows.append({"state": state, "case_id": f"{state}_{step}", "batch_sha256": group["native_batch_sha256"],
                             "arm": arm, "domain": domain, "fresh": state == "fresh",
                             "main_norm": j, "aux_norm": auxiliary, "q_unweighted": auxiliary / j if j else None})
    return historical_reference(rows)


def advisory_interval(rows, *, scopes, local_cap=LOCAL_ADVISORY_CAP):
    """A sufficient geometric bound on the observed local and global rotated vectors."""
    limits = []
    for row in rows:
        domain, scope = row["domain"], row["scope"]
        if scope not in scopes or domain not in (*GLOBAL_DOMAINS, *LOCAL_DOMAINS):
            continue
        cap = GLOBAL_ADVISORY_CAP if domain in GLOBAL_DOMAINS else local_cap
        for arm, key in zip(ARMS, ("aonly_norm", "an_norm"), strict=True):
            auxiliary = row[key]
            if auxiliary > 0.:
                limits.append({"upper": cap * row["j_norm"] / auxiliary, "state": row["state"],
                               "batch_step": row["batch_step"], "scope": scope, "arm": arm, "domain": domain, "cap": cap})
    require(limits, "Advisory perturbation analysis requires at least one active measured gradient")
    domains = {domain: min((row for row in limits if row["domain"] == domain), key=lambda row: row["upper"])
               for domain in (*GLOBAL_DOMAINS, *LOCAL_DOMAINS) if any(row["domain"] == domain for row in limits)}
    witness = min(domains.values(), key=lambda row: row["upper"])
    return {"lower": 0.0, "upper": witness["upper"], "witness": witness, "by_domain": domains}


def nonnegative_projection_limit(rows, *, scopes):
    constraints = []
    for row in rows:
        if row["scope"] not in scopes or row["domain"] == "neck16":
            continue
        for arm, norm, cosine in zip(ARMS, ("aonly_norm", "an_norm"), ("j_aonly_cosine", "j_an_cosine"), strict=True):
            if row[cosine] is not None and row[cosine] < 0.:
                constraints.append({"upper": row["j_norm"] / (-row[norm] * row[cosine]),
                                    **{k: row[k] for k in ("state", "batch_step", "domain", "scope")}, "arm": arm})
    return min(constraints, key=lambda item: item["upper"]) if constraints else None


def sensitivity(rows, values):
    output = []
    for row in rows:
        for coefficient in values:
            j = row["j_norm"]
            a_joint = joint_stats(j, row["aonly_norm"], row["j_aonly_cosine"], coefficient)
            an_joint = joint_stats(j, row["an_norm"], row["j_an_cosine"], coefficient)
            difference = arm_difference(row, coefficient, a_joint, an_joint)
            for arm, joint in zip(ARMS, (a_joint, an_joint), strict=True):
                contribution = row["full_batch_fraction"]
                output.append({"lambda": coefficient, "state": row["state"], "batch_step": row["batch_step"],
                               "scope": row["scope"], "domain": row["domain"], "arm": arm, **joint,
                               "weighted_contribution_to_batch_ratio": (contribution * joint["weighted_aux_ratio"]
                                   if contribution is not None and joint["weighted_aux_ratio"] is not None else None), **difference})
    return output


def metric_range(rows, key):
    available = [row for row in rows if row[key] is not None]
    if not available:
        return None
    low, high = min(available, key=lambda row: row[key]), max(available, key=lambda row: row[key])
    return {"min": low[key], "median": median(row[key] for row in available), "max": high[key], "n": len(available),
            "min_at": f"{low['state']}/{low['batch_step']}", "max_at": f"{high['state']}/{high['batch_step']}"}


def summarize(sweep, values):
    summary = []
    for coefficient in values:
        for scope in ("batch", "burn_class"):
            for domain in DOMAINS:
                for arm in ARMS:
                    rows = [r for r in sweep if r["lambda"] == coefficient and r["scope"] == scope and r["domain"] == domain and r["arm"] == arm]
                    if rows:
                        summary.append({"lambda": coefficient, "scope": scope, "domain": domain, "arm": arm,
                                        **{field: metric_range(rows, field) for field in (
                                            "weighted_aux_ratio", "joint_norm_ratio", "joint_to_j_degrees",
                                            "joint_arm_difference_degrees", "signed_parallel_ratio", "weighted_contribution_to_batch_ratio")}})
    return summary


def directions(rows):
    summary = []
    for state in (*STATES, "all"):
        for scope in ("batch", "burn_class"):
            for domain in DOMAINS:
                selected = [r for r in rows if r["scope"] == scope and r["domain"] == domain and (state == "all" or r["state"] == state)]
                if selected:
                    summary.append({"state": state, "scope": scope, "domain": domain,
                                    **{key: metric_range(selected, key) for key in ("j_norm", "aonly_norm", "an_norm", "j_aonly_cosine",
                                                                                   "j_an_cosine", "aonly_an_cosine")}})
    return summary


def point_findings(sweep, values):
    findings = []
    for coefficient in values:
        for scope in ("batch", "burn_class"):
            selected = [row for row in sweep if row["lambda"] == coefficient and row["scope"] == scope]
            record = {"lambda": coefficient, "scope": scope}
            for name, domains in (("global", GLOBAL_DOMAINS), ("proto_weights", LOCAL_DOMAINS[:1]),
                                  ("proto_activation", LOCAL_DOMAINS[1:])):
                eligible = [row for row in selected if row["domain"] in domains]
                record[name] = {field: metric_range(eligible, field) for field in (
                    "weighted_aux_ratio", "joint_to_j_degrees", "signed_parallel_ratio", "joint_arm_difference_degrees",
                    "weighted_contribution_to_batch_ratio")}
            findings.append(record)
    return findings


def analyze(raw, raw_sha):
    burn_step, groups = read_matrix(raw)
    rows = [row for group in groups for row in expand(group)]
    batch_only = advisory_interval(rows, scopes=("batch",))
    conservative = advisory_interval(rows, scopes=("batch", "burn_class"))
    useful = conservative["upper"]
    # Only a compact, auditable point within the data-supported range is suggested.
    example = float(math.floor(useful)) if useful >= 1. else useful / 2.
    values = sorted(set(SENSITIVITY_POINTS) | {example})
    sweep = sensitivity(rows, values)
    report = {"schema": "PCSS_V04_LAMBDA_AUDIT_OFFLINE_V1", "source_receipt_sha256": raw_sha, "split": "TRAIN",
              "execution_counts": raw["execution_counts"], "states": list(STATES), "burn_step": burn_step,
              "batch_steps": sorted(ORIGINAL_BATCHES | {burn_step}), "case_count": len(raw["cases"]),
              "same_decoder_initial_sha256": raw["cases"][0].get("decoder_initial_sha256"),
              "tensor_gram_sha256": raw.get("tensor_gram_sha256"),
              "burn_count_by_state": {group["state"]: group["burn_count"] for group in groups if group["scope"] == "burn_class"},
              "burn_full_batch_fraction_by_state": {group["state"]: group["full_batch_fraction"] for group in groups if group["scope"] == "burn_class"},
              "formal_lambda": None, "pilot_authorized": False, "reference_original_three_batches": state_reference(groups, burn_added=False),
              "reference_burn_added_batches": state_reference(groups, burn_added=True),
              "advisory": {"global_aux_to_j_max": GLOBAL_ADVISORY_CAP, "local_aux_to_j_max": LOCAL_ADVISORY_CAP,
                           "batch_only": batch_only, "including_burn_class_stress": conservative,
                           "nonfrozen_example": example, "lambda_24_inside": 24. <= conservative["upper"],
                           "historical_tradeoff_inside": HISTORICAL_TRADEOFF <= conservative["upper"]},
              "nonnegative_projection": {"batch_only": nonnegative_projection_limit(rows, scopes=("batch",)),
                                         "including_burn_class_stress": nonnegative_projection_limit(rows, scopes=("batch", "burn_class"))},
              "local_cap_sensitivity": [{"local_cap": cap, "batch_only_upper": advisory_interval(rows, scopes=("batch",), local_cap=cap)["upper"],
                                         "including_burn_class_stress_upper": advisory_interval(rows, scopes=("batch", "burn_class"), local_cap=cap)["upper"]}
                                        for cap in (.25, .50, .75, 1.)],
              "point_findings": point_findings(sweep, sorted(set(PRIMARY_POINTS) | {example})),
              "lambda_grid": values, "directions": directions(rows), "sensitivity": summarize(sweep, values)}
    return report, rows, sweep


def label_state(state):
    return {"fresh": "Fresh", "e5": "E5", "e50": "E50", "all": "合并"}[state]


def label_scope(scope):
    return {"batch": "完整 Batch32", "burn_class": "Burn 单类"}[scope]


def label_domain(domain):
    return {"backbone": "Backbone", "neck": "Neck", "neck16": "Neck16",
            "proto_cv2_weights": "Proto.cv2 权重", "proto_cv2_activation": "Proto.cv2 激活"}[domain]


def pct(value):
    return f"{100. * value:.4g}%" if value is not None else "—"


def num(value):
    return f"{value:.6g}" if value is not None else "—"


def bounds(info, format_value=num):
    return f"{format_value(info['min'])} 到 {format_value(info['max'])}" if info else "—"


def mid(info):
    return num(info["median"]) if info else "—"


def witness(witness):
    return f"{label_state(witness['state'])} / {witness['batch_step']} / {witness['arm']} / {label_domain(witness['domain'])}"


def historical_line(result):
    interval = result.get("interval")
    if not interval:
        return "当前账本缺少可计算的历史参考约束。"
    sign = "下界高于上界，区间为空" if interval["lower"] > interval["upper"] else "上下界给出历史尺度区间"
    return f"λ 下界 `{num(interval['lower'])}`，上界 `{num(interval['upper'])}`。{sign}。"


def render(report):
    advisory = report["advisory"]
    actual_window, conservative = advisory["batch_only"], advisory["including_burn_class_stress"]
    example = advisory["nonfrozen_example"]
    burn_counts = "、".join(f"{label_state(state)} {count} 例" for state, count in report["burn_count_by_state"].items())
    fraction = report["burn_full_batch_fraction_by_state"]["fresh"]
    lines = [
        "# PCSS v0.4 TRAIN Lambda 梯度方向审计", "",
        f"在 Fresh、J1 E5、J1 E50 上分别测量四个固定 TRAIN Batch32，共 {report['case_count']} 个同图用例。"
        f"保留原有 355、932、2064，增加含 Burn 的 {report['burn_step']}。Burn 单类目标覆盖 {burn_counts}。"
        "两臂共享原生 J1 主梯度与 Decoder 初值。优化器更新、VAL、TEST 均为 0。", "",
        "| λ | 测量范围 | Backbone/Neck 最大辅助/J | Proto.cv2 权重最大辅助/J | Proto.cv2 激活最大辅助/J | Proto.cv2 激活最大合成旋转 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in report["point_findings"]:
        ratios = [row[domain]["weighted_aux_ratio"] for domain in ("global", "proto_weights", "proto_activation")]
        angle = row["proto_activation"]["joint_to_j_degrees"]
        ratio_text = " | ".join(pct(ratio["max"] if ratio else None) for ratio in ratios)
        lines.append(f"| {num(row['lambda'])} | {label_scope(row['scope'])} | {ratio_text} | {num(angle['max']) if angle else '—'}° |")
    readouts = {(row["lambda"], row["scope"]): row for row in report["point_findings"]}
    if advisory["lambda_24_inside"]:
        headroom = 1. - 24. / conservative["upper"]
        lines.extend(["", f"**λ=24 是本轮建议优先审计的测点。** 距建议区间上界留有约 `{pct(headroom)}` 的系数余量。"
                      f"λ={num(example)} 用于查看靠近上界的敏感性。两个数值都保持未冻结。"])
    if not advisory["historical_tradeoff_inside"]:
        compromise = readouts[HISTORICAL_TRADEOFF, "batch"]["proto_weights"]
        projection = 1. + compromise["signed_parallel_ratio"]["min"]
        lines.extend(["", f"**λ={num(HISTORICAL_TRADEOFF)} 超出本轮建议范围。** 完整批 Proto.cv2 权重最大转角为 "
                      f"`{num(compromise['joint_to_j_degrees']['max'])}°`，"
                      f"其最小 J 轴保留投影为 `{pct(projection)}`。"])
    burn_at_24 = readouts[24., "burn_class"]
    burn_parts = [burn_at_24[d]["weighted_contribution_to_batch_ratio"] for d in ("global", "proto_weights", "proto_activation")]
    if all(burn_parts):
        parts = "、".join(pct(fact["max"]) for fact in burn_parts)
        lines.extend(["", f"λ=24 下，Burn 在实际完整辅助目标的加权分量分别达到主梯度的 {parts}，"
                      "顺序为 Backbone/Neck、Proto.cv2 权重和 Proto.cv2 激活。"])
    lines.extend(["",
        "## 实测口径", "",
        "`J` 是原生 `YOLO + 8·SupCon` 的裁剪前梯度。`A-only` 和 `A/N` 是各自未乘 λ 的 PCSS 梯度。"
        "Backbone 为原生层 0–10，Neck 为 11–16，Neck16 单独诊断。Proto.cv2 共享参数与 A 路径激活分别统计。"
        "Burn 单类梯度沿用全局 Burn 权重，分母为该批有效 Burn 配对数；J 仍取同一完整 Batch32。", "",
        "Burn 单类用于检验独立观察该类损失时的局部尺度。"
        f"逐例表另列 `n_Burn/n_valid`（{pct(fraction)}）加权后的梯度量，"
        "对应该类在完整辅助目标中的份额，仍需与其他类别向量相加才能得到实际完整梯度。", "",
        "## 历史参照和本轮建议", "",
        f"- EXP18 曾使用 1%–3% 的历史 J1 Backbone 中位数和 Backbone/Neck 逐例 10% 上限。"
        f"本轮对原三批离线复算。{historical_line(report['reference_original_three_batches'])}",
        f"- 加入含 Burn 批的完整目标后。{historical_line(report['reference_burn_added_batches'])}"
        "两组计算使用同一历史参照。1%–3% 范围用于比较实验尺度。", "",
        "以下范围采用本轮提出的扰动约束。两臂所有测点的 Backbone/Neck 加权辅助 L2 取主梯度的 10% 以内，"
        "Proto.cv2 权重与 A 激活各取主梯度的一半以内。在最不利方向下，这些幅度分别把合成向量相对 J 的转角限制在 5.74° 和 30°，"
        "并保留至少 90% 和 50% 的 J 轴投影。采纳这组幅度属于新的研究判断，尚待审计。", "",
        f"- **按实际完整辅助目标**，实测共同区间 `0 < λ ≤ {num(actual_window['upper'])}`。"
        f"限制测点为 {witness(actual_window['witness'])}。",
        f"- **纳入 Burn 单类压力测点**，实测共同区间 `0 < λ ≤ {num(conservative['upper'])}`。"
        f"限制测点为 {witness(conservative['witness'])}。区间内示例为 **λ={num(example)}**。", "",
        "| 域 | 完整 Batch32 上界 | 限制测点 | 加入 Burn 单类上界 | 限制测点 |",
        "|---|---:|---|---:|---|",
    ])
    for domain in (*GLOBAL_DOMAINS, *LOCAL_DOMAINS):
        base_limit, stressed_limit = actual_window["by_domain"].get(domain), conservative["by_domain"].get(domain)
        if base_limit is not None and stressed_limit is not None:
            lines.append(f"| {label_domain(domain)} | {num(base_limit['upper'])} | {witness(base_limit)} | "
                         f"{num(stressed_limit['upper'])} | {label_scope(stressed_limit['scope'])} / {witness(stressed_limit)} |")
    lines.extend(["", "Backbone/Neck 上限维持 10% 时，局部幅度上限变化对应以下共同范围。", "",
                  "| 局部两域幅度上限 | 完整 Batch32 λ 上界 | 加入 Burn 单类 λ 上界 |",
                  "|---:|---:|---:|"])
    for row in report["local_cap_sensitivity"]:
        lines.append(f"| {pct(row['local_cap'])} | {num(row['batch_only_upper'])} | {num(row['including_burn_class_stress_upper'])} |")
    projection = report["nonnegative_projection"]
    if all(projection.values()):
        lines.extend(["", f"只要求已测联合梯度在 J 轴上的投影非负，完整批的数学上界为 `{num(projection['batch_only']['upper'])}`，"
                      f"加入 Burn 单类后为 `{num(projection['including_burn_class_stress']['upper'])}`。"
                      "这个几何上界由负向平行分量推得，对旋转与局部幅度没有额外约束。"])
    lines.extend(["",
        "两组区间是当前四批、三个初始化状态和一组 Decoder 初值所支持的扰动上界。"
        "辅助损失的学习收益、其他 Burn 批覆盖和更长训练过程中的梯度分布仍待验证。正式 λ 保持未定，Pilot 保持 HOLD。", "",
        "## 梯度方向", "",
        "以下给出状态内各批的 L2 中位数和方向余弦区间。负余弦代表反向投影；联合梯度的实际旋转还取决于辅助梯度量级。", "",
        "| 状态 | 范围 | 域 | J L2 中位数 | A-only L2 中位数 | A/N L2 中位数 | J ↔ A-only 余弦 | J ↔ A/N 余弦 | A-only ↔ A/N 余弦 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["directions"]:
        if row["state"] == "all":
            continue
        lines.append(f"| {label_state(row['state'])} | {label_scope(row['scope'])} | {label_domain(row['domain'])} | "
                     f"{mid(row['j_norm'])} | {mid(row['aonly_norm'])} | {mid(row['an_norm'])} | "
                     f"{bounds(row['j_aonly_cosine'])} | {bounds(row['j_an_cosine'])} | {bounds(row['aonly_an_cosine'])} |")
    activation = next(row for row in report["directions"] if row["state"] == "all" and row["scope"] == "batch" and row["domain"] == "proto_cv2_activation")
    lines.extend(["", f"完整批 Proto.cv2 激活的主辅余弦范围为 A-only `{bounds(activation['j_aonly_cosine'])}`、"
                  f"A/N `{bounds(activation['j_an_cosine'])}`。两臂辅助梯度的直接余弦为 `{bounds(activation['aonly_an_cosine'])}`。"
                  "这些角度描述同一批、同一初始化下的局部梯度几何，辅助训练收益需要单独实验。"])
    lines.extend(["", "## λ 敏感性", "",
                  "给定 `r=λ‖aux‖/‖J‖`、`c=cos(J,aux)`，合成范数比为 `hypot(1+r·c, r·sqrt(1−c²))`，"
                  "对 J 的角度由同一平行与正交分量计算。两条合成梯度的夹角由 A-only 与 A/N 的直接余弦、两臂范数及同一 J 求出。"
                  "所有 λ 点复用一次实测 VJP，无额外训练或参数更新。", "",
                  "表中逐例上限沿用上一节提出的幅度，Neck16 用于定位。完整批和 Burn 单类显示为各自的范围。", "",
                  "| λ | 范围 | 域 | 臂 | 辅助/J 最大值 | 测点 | 合成/J 范数范围 | 对 J 最大转角 | 两臂合成最大夹角 | 幅度参照 |",
                  "|---:|---|---|---|---:|---|---:|---:|---:|---|"])
    for row in report["sensitivity"]:
        if row["lambda"] not in (*PRIMARY_POINTS, example):
            continue
        ratio = row["weighted_aux_ratio"]
        angle, joint_angle = row["joint_to_j_degrees"], row["joint_arm_difference_degrees"]
        cap = GLOBAL_ADVISORY_CAP if row["domain"] in GLOBAL_DOMAINS else LOCAL_ADVISORY_CAP if row["domain"] in LOCAL_DOMAINS else None
        status = "诊断域" if cap is None else "区间内" if ratio is not None and ratio["max"] <= cap else "越界"
        lines.append(f"| {num(row['lambda'])} | {label_scope(row['scope'])} | {label_domain(row['domain'])} | {row['arm']} | "
                     f"{pct(ratio['max']) if ratio else '—'} | {ratio['max_at'] if ratio else '—'} | {bounds(row['joint_norm_ratio'])} | "
                     f"{num(angle['max']) if angle else '—'}° | {num(joint_angle['max']) if joint_angle else '—'}° | {status} |")
    lines.extend(["", f"原始梯度回执 SHA-256 为 `{report['source_receipt_sha256']}`。", "",
                  "[复算与摘要](lambda_audit.json) · [逐例未加权梯度与直接余弦](gradient_directions.csv) · [逐例 λ 敏感性](lambda_sensitivity.csv)", ""])
    return "\n".join(lines)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.read_bytes()
    report, rows, sweep = analyze(json.loads(source), hashlib.sha256(source).hexdigest())
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "lambda_audit.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    write_csv(args.output / "gradient_directions.csv", rows)
    write_csv(args.output / "lambda_sensitivity.csv", sweep)
    with (args.output / "LAMBDA_AUDIT.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render(report))
    print(json.dumps({"advisory": report["advisory"], "formal_lambda": None}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
