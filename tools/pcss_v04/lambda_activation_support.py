"""Recompute Proto.cv2 activation metrics on the observed auxiliary support."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FEATURE = "activation.proto_cv2_a"


def support_metrics(j, aonly, an, support=None):
    if not j.shape == aonly.shape == an.shape:
        raise ValueError("Expected identical activation coordinates")
    gram = np.zeros((3, 3), dtype=np.float64)
    sizes = {key: 0 for key in ("aonly_nonzero", "an_nonzero", "intersection", "union")}
    flat = [g.reshape(-1) for g in (j, aonly, an)]
    support = flat[1:] if support is None else [g.reshape(-1) for g in support]
    if any(g.shape != flat[0].shape for g in support):
        raise ValueError("Support and activation coordinates must match")
    chunk = 1 << 19
    for offset in range(0, j.size, chunk):
        first, second, third = [g[offset:offset + chunk] for g in flat]
        left, right = [g[offset:offset + chunk] != 0 for g in support]
        footprint = left | right
        for key, values in zip(sizes, (left, right, left & right, footprint), strict=True):
            sizes[key] += int(values.sum())
        values = np.stack([g[footprint].astype(np.float64) for g in (first, second, third)])
        gram += np.einsum("ik,jk->ij", values, values)
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite activation support gradients")
    norms = np.sqrt(np.diag(gram))

    def cosine(first, second):
        denom = float(norms[first] * norms[second])
        return float(np.clip(gram[first, second] / denom, -1., 1.)) if denom else None

    return {
        **sizes, "coordinates": j.size, "support_fraction": sizes["union"] / j.size,
        "j_norm": float(norms[0]), "aonly_norm": float(norms[1]), "an_norm": float(norms[2]),
        "j_aonly_cosine": cosine(0, 1), "j_an_cosine": cosine(0, 2), "aonly_an_cosine": cosine(1, 2),
        "aonly_over_j": float(norms[1] / norms[0]) if norms[0] else None,
        "an_over_j": float(norms[2] / norms[0]) if norms[0] else None,
    }


def mark_candidates(metrics):
    values = {}
    for coefficient in (16., 24., 31., 56.249):
        arms = {}
        for arm in ("aonly", "an"):
            ratio = metrics[arm + "_over_j"]
            cosine = metrics["j_" + arm + "_cosine"]
            if ratio is None or cosine is None:
                arms[arm] = None
                continue
            r = coefficient * ratio
            projection = 1. + r * cosine
            rotation = math.degrees(math.atan2(r * math.sqrt(max(0., 1. - cosine ** 2)), projection))
            arms[arm] = {"weighted_aux_to_j": r, "joint_rotation_degrees": rotation,
                         "joint_projection_on_j_ratio": projection}
        values[str(coefficient)] = arms
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.raw.read_bytes()
    data = json.loads(source)
    rows = []
    for case in data["cases"]:
        audit = case["raw_archive"]
        path = args.raw.parent / audit["file"]
        with path.open("rb") as stream:
            if path.stat().st_size != audit["bytes"] or hashlib.file_digest(stream, "sha256").hexdigest() != audit["sha256"]:
                raise ValueError("Gradient archive does not match receipt")
        with np.load(path, allow_pickle=False) as gradients:
            j = gradients[f"j/{FEATURE}"]
            mixed = gradients[f"aonly/{FEATURE}"], gradients[f"an/{FEATURE}"]
            scopes = [("mixed", mixed, None)]
            if case["burn"]:
                burn = gradients[f"burn_aonly/{FEATURE}"], gradients[f"burn_an/{FEATURE}"]
                scopes.extend([("burn_only", burn, None), ("mixed_on_burn_support", mixed, burn)])
            for scope, components, support in scopes:
                metrics = support_metrics(j, *components, support=support)
                rows.append({"case_id": case["case_id"], "scope": scope, **metrics,
                             "sensitivity": mark_candidates(metrics)})
    cap = .5
    limits = {}
    for scope in sorted({row["scope"] for row in rows}):
        ratio, case_id, arm = max((r[arm + "_over_j"], r["case_id"], arm)
                                 for r in rows if r["scope"] == scope for arm in ("aonly", "an"))
        limits[scope] = {"max_unweighted_ratio": ratio, "max_lambda_at_advisory_half": cap / ratio,
                         "case_id": case_id, "arm": arm}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"source_sha256": hashlib.sha256(source).hexdigest(), "verified_dense_archives": len(data["cases"]),
                   "scope": "union of nonzero native-dtype auxiliary activation gradient coordinates",
                   "advisory_activation_caps": limits,
                   "cases": rows}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
