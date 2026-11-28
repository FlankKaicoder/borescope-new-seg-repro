"""Read-only reduction of named gradients to one shared AMP candidate."""

from bisect import bisect_left, bisect_right
from fractions import Fraction
import math
from statistics import median
import struct

from .common import require
from .lambda_profile import ARMS, COMPONENTS


def case_order(profile):
    return [(state["state"], case["step"]) for state in profile["states"] for case in profile["cases"]]


def _positive_fp32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def solve(rows, profile):
    require([(row["state"], row["step"]) for row in rows] == case_order(profile), "Incomplete lambda case matrix")
    targets = {name: Fraction(value) for name, value in profile["ratio_targets"].items()}
    lower, upper, history = [], [], []
    for state in profile["states"]:
        label = state["state"]
        for arm in ARMS:
            block = [row for row in rows if row["state"] == label]
            for row in block:
                for domain in ("backbone", "neck"):
                    q = row["metrics"][arm][domain]["q"]
                    if q is None and domain == "neck":
                        continue
                    require(q is not None and math.isfinite(q) and q >= 0., "Invalid auxiliary/main ratio")
                    if q:
                        upper.append((targets["pointwise_max"] / Fraction(q),
                                      [label, row["step"], arm, domain, "pointwise"]))
            if state["position"] != 0:
                m = median(row["metrics"][arm]["backbone"]["q"] for row in block)
                require(m > 0. and math.isfinite(m), f"Zero or invalid historical median: {label}/{arm}")
                history.append({"state": label, "arm": arm, "median_backbone_q": m})
                key = [label, None, arm, "backbone", "historical_median"]
                lower.append((targets["historical_median_min"] / Fraction(m), key))
                upper.append((targets["historical_median_max"] / Fraction(m), key))
    lo, lower_at = max(lower, key=lambda term: term[0])
    hi, upper_at = min(upper, key=lambda term: term[0])
    require(0 < lo <= hi, f"No common lambda interval: lower={lower_at}, upper={upper_at}")

    # Bit patterns are ordered by value for positive finite binary32, including subnormals.
    positive_bits = range(1, 0x7f800000)
    first = bisect_left(positive_bits, lo, key=_positive_fp32)
    last = bisect_right(positive_bits, hi, key=_positive_fp32)-1
    require(first <= last, "Common interval contains no positive finite FP32 value")
    smallest, largest = _positive_fp32(positive_bits[first]), _positive_fp32(positive_bits[last])
    nominal_log = math.log(float(targets["nominal"])) - math.fsum(
        math.log(row["median_backbone_q"]) for row in history) / len(history)
    clipped_log = min(max(nominal_log, math.log(smallest)), math.log(largest))
    candidate = struct.unpack("<f", struct.pack("<f", min(max(math.exp(clipped_log), smallest), largest)))[0]
    value = Fraction(candidate)
    require(all(bound <= value for bound, _ in lower) and all(value <= bound for bound, _ in upper),
            "Rounded FP32 candidate violates a frozen inequality")
    return {"candidate_lambda": candidate, "fp32_bits": struct.pack(">f", candidate).hex(),
            "lower": str(lo), "upper": str(hi), "lower_at": lower_at, "upper_at": upper_at,
            "fp32_min": smallest, "fp32_max": largest, "nominal_log": nominal_log,
            "historical_medians": history}


def metrics(gradients):
    import numpy as np
    from diagnostics.exp17_j2_r4c_v3.analyze import compare
    require(set(gradients) == set(COMPONENTS), "Expected one main and two auxiliary gradient sets")
    main = gradients["main"]
    names = list(main)
    require(all(list(g) == names and all(v.dtype == np.float32 and v.shape == main[k].shape and np.isfinite(v).all()
                for k, v in g.items()) for g in gradients.values()), "Named gradient set differs or is nonfinite")
    model_layers = {n: int(n.split(".")[1]) for n in names if n.startswith("model.")}
    domains = {
        "backbone": [n for n, i in model_layers.items() if 0 <= i <= 10],
        "neck": [n for n, i in model_layers.items() if 11 <= i <= 16],
        "neck16": [n for n, i in model_layers.items() if i == 16],
        "state_head": [n for n in names if n.startswith("state_head.")],
    }
    require(all(domains.values()), "Lambda gradient domain missing")
    result = {arm: {} for arm in ARMS}
    for domain, keys in domains.items():
        vectors = {component: np.concatenate([g[k].ravel() for k in keys]).astype(np.float64)
                   for component, g in gradients.items()}
        for arm in ARMS:
            row = compare(vectors["main"], vectors[arm])
            main_norm, aux_norm = row["A_L2"], row["B_L2"]
            require(math.isfinite(main_norm) and math.isfinite(aux_norm), "Nonfinite gradient norm")
            if domain == "backbone":
                require(main_norm > 0., "Backbone main gradient is zero")
            if domain == "neck":
                require(main_norm > 0. or aux_norm == 0., "Neck main gradient is zero with nonzero auxiliary gradient")
            ratio = aux_norm / main_norm if domain in ("backbone", "neck") and main_norm else None
            require(ratio is None or math.isfinite(ratio), "Nonfinite auxiliary/main ratio")
            result[arm][domain] = {"main_norm": main_norm, "aux_norm": aux_norm, "q": ratio, "cosine": row["cosine"]}
    return result
