"""Offline A02 TRAIN probe readout. Verified aggregate tables, no models, no new training decisions."""
import argparse
from collections import defaultdict
import csv
import io
import math
from pathlib import Path
from statistics import median

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from . import reduce
from .a02 import COMMON, STRESS, SEED142

DOMAINS = ("backbone", "p3", "proto_cv2")
AUX = ("supcon", "pcss")
EPS = 1e-12
METRICS = (
    "native_l2", "o2m_l2", "o2m_weight", "o2m_weighted_l2", "o2m_ratio",
    "supcon_l2", "supcon_weighted_l2", "supcon_ratio", "cos_native_supcon",
    "pcss_l2", "pcss_weighted_l2", "pcss_ratio", "cos_native_pcss", "cos_supcon_pcss",
    "cos_native_joint", "joint_l2", "joint_ratio", "ref_preclip", "joint_preclip",
    "ref_postclip", "joint_postclip", "ref_update_l2", "joint_update_l2",
    "update_difference_l2", "cos_ref_joint_update", "ref_descent", "joint_descent",
    "descent_change", "descent_loss",
)
KEY = ("seed", "source", "epoch", "phase", "arm", "probe_set", "domain", "reference")


def cohort(row):
    u = row["step"]
    if row["seed"] == 142:
        require(u in SEED142, "Unexpected replication probe")
        return "replication"
    require(row["seed"] == 42 and u in COMMON + STRESS, "Unregistered probe")
    return "common" if u in COMMON else "stress"


def ratio(value, denominator):
    return None if value is None or denominator <= EPS else value / denominator


def probe_rows(observations):
    """Match A and, where present, N by sealed identities. Never publish individual sample identities."""
    out, classes, native, paired = [], [], {}, {}
    for r in observations:
        step = r["step"]
        src = r["source"]
        key = r["seed"], step
        arm = r["arm"]
        present = arm == "pcss"
        a = tuple(r["identity"][f] for f in ("native_batch_sha256", "trace_sha256"))
        n = tuple(r["identity"][f] for f in ("n_replay_sha256", "matching_sha256", "roi_target_sha256"))
        require(all(a) and native.setdefault(key, a) == a, "Different A or augmentation at same U")
        if present:
            require(all(n) and paired.setdefault(key, n) == n and sum(r["classes"]) > 0 and r["n_slots"] > 0,
                    "Different N or target at same U")
        else:
            require(not any(n) and not sum(r["classes"]) and not r["n_slots"], "Unexpected N")
        ref = "native_supcon" if present else "native"
        rate = {"scale_start": .0001, "scale_end": .00005}.get(r["phase"], src["prior_lr"][0])
        require(set(r["updates"]) == ({"native", "native_supcon", "joint"} if present else {"native", "joint"})
                and all(x["rate"] == rate and 0 <= x["postclip"] <= 10.001 for x in r["updates"].values()),
                "Unexpected disposable optimizer")
        require(bool(r["class_terms"]) == (present and step == 2060 and r["phase"] == "history"),
                "Class decomposition scope")
        head = dict(seed=r["seed"], source=src["parent"].split("/")[0], epoch=src["epoch"], phase=r["phase"],
                    arm=arm, probe_set=cohort(r), step=step, reference=ref, adamw_step=src["step"],
                    criterion_clock=r["criterion"]["updates"], rate=rate, o2m_weight=r["weights"]["o2m"],
                    o2o_weight=r["weights"]["o2o"], supcon_weight=r["weights"]["supcon"],
                    pcss_weight=r["weights"]["pcss"], paired_roi=sum(r["classes"]), n_slots=r["n_slots"])
        for domain in DOMAINS:
            g = r["domains"][domain]
            raw, weighted, normrat, cos = (g[k] for k in ("l2","weighted_l2","weighted_over_native","cosine"))
            require(raw["native"] >= 0 and raw["joint"] >= 0 and raw["o2m"] is not None
                    and raw["o2o"] is None and (raw.get("pcss") is not None) == present
                    and (raw.get("supcon") is not None) == (arm != "j0" and domain != "proto_cv2"),
                    "Disconnected or unexpected shared graph")
            for term in ("o2m", "o2o", *AUX):
                v = raw.get(term)
                w = None if v is None else v*r["weights"][term]
                require((v is None or v >= 0) and weighted.get(term) == w
                        and normrat.get(term) == ratio(w, raw["native"]), "Gradient ratio drift")
            require(all(v is None or -1 <= v <= 1 for v in cos.values()), "Invalid gradient cosine")
            c = r["contrasts"][domain]
            base, joint = r["updates"][ref], r["updates"]["joint"]
            aa, bb = base["domains"][domain], joint["domains"][domain]
            first, second = aa["descent"], bb["descent"]
            loss = ratio(first - second, first)
            require(c["reference"] == ref and c["descent_loss"] == loss and c["difference_l2"] >= 0,
                    "Projection formula drift")
            out.append(dict(**head, domain=domain, native_l2=raw["native"], joint_l2=raw["joint"],
                            joint_ratio=ratio(raw["joint"], raw["native"]),
                            **{f"{term}_l2":raw.get(term) for term in ("o2m","o2o",*AUX)},
                            **{f"{term}_weighted_l2":weighted.get(term) for term in ("o2m","o2o",*AUX)},
                            **{f"{term}_ratio":normrat.get(term) for term in ("o2m","o2o",*AUX)},
                            cos_native_supcon=cos.get("native/supcon"), cos_native_pcss=cos.get("native/pcss"),
                            cos_supcon_pcss=cos.get("supcon/pcss"), cos_native_joint=cos["native/joint"],
                            ref_preclip=base["preclip"], ref_postclip=base["postclip"],
                            joint_preclip=joint["preclip"], joint_postclip=joint["postclip"],
                            ref_update_l2=aa["l2"], joint_update_l2=bb["l2"],
                            cos_ref_joint_update=c["cosine"], update_difference_l2=c["difference_l2"],
                            cos_descent_ref=aa["cosine_to_descent"], cos_descent_joint=bb["cosine_to_descent"],
                            ref_descent=first, joint_descent=second, descent_change=second-first, descent_loss=loss,
                            denominator=("negative" if first < 0 else "too_small" if first <= EPS else "positive"),
                            ref_negative=first < 0, joint_negative=second < 0,
                            positive_to_negative=first > EPS and second < 0,
                            loss_ge_quarter=None if loss is None else loss >= .25))
            if r["class_terms"]:
                decomp = r["class_terms"]
                ids = (0,1,2,3,4,6)
                require(set(decomp) == set(map(str,ids)) and math.isclose(
                    sum(x["component"] for x in decomp.values()),r["loss"]["pcss"],rel_tol=2e-5,abs_tol=2e-6),
                    "U2060 class sum")
                for cls,count in zip(ids, r["classes"], strict=True):
                    part = decomp[str(cls)]
                    v = part["domains"][domain]
                    require(part["count"] == count > 0 and v["l2"] is not None, "U2060 class coverage")
                    classes.append(dict(**head, domain=domain, cls=cls, instances=count,
                                        component=part["component"], component_l2=v["l2"],
                                        weighted_ratio=ratio(24*v["l2"],raw["native"]),
                                        cos_native=v["cosine_to_native"]))
    return out, classes


def describe(items, fields):
    result = {}
    for name in fields:
        values = [r[name] for r in items if r[name] is not None]
        result[name+"_n"] = len(values)
        result[name+"_median"] = median(values) if values else None
        if name in ("supcon_ratio","pcss_ratio","descent_loss","ref_descent","joint_descent"):
            result[name+"_min"] = min(values, default=None)
            result[name+"_max"] = max(values, default=None)
    return result


def groups(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in KEY)].append(row)
    result = []
    for ids, items in sorted(buckets.items()):
        valid = [r for r in items if r["descent_loss"] is not None]
        require(len(items) == len({r["step"] for r in items}), "Duplicate probe")
        result.append(dict(**dict(zip(KEY, ids, strict=True)), n=len(items),
                           ref_negative=sum(r["ref_negative"] for r in items),
                           ref_zero_or_tiny=sum(r["denominator"] == "too_small" for r in items),
                           joint_negative=sum(r["joint_negative"] for r in items),
                           positive_to_negative=sum(r["positive_to_negative"] for r in items),
                           loss_ge_quarter=sum(r["loss_ge_quarter"] for r in valid),
                           ref_clipped=sum(r["ref_preclip"] > 10 for r in items),
                           joint_clipped=sum(r["joint_preclip"] > 10 for r in items),
                           **describe(items, METRICS)))
    return result


def compare(rows):
    """Only contrasts matched by seed, actual A/trace, conditional N, domain and step. Never pool seeds."""
    index = {(r["seed"],r["source"],r["epoch"],r["phase"],r["step"],r["domain"]):r for r in rows}
    require(len(index) == len(rows), "Duplicate A02 identity")
    pairs = []
    group_columns = ("comparison","seed","source_a","source_b","epoch_a","epoch_b",
                     "phase_a","phase_b","arm","probe_set","domain")
    fields = ("native_l2","o2m_l2","o2m_weight","supcon_l2","supcon_ratio","cos_native_supcon",
              "pcss_l2","pcss_ratio","cos_native_pcss","cos_supcon_pcss","cos_native_joint",
              "ref_preclip","joint_preclip","update_difference_l2","cos_ref_joint_update",
              "ref_descent","joint_descent","descent_loss")
    for b in rows:
        task, epoch, phase = b["source"], b["epoch"], b["phase"]
        refs = []
        if phase == "scale_end":
            refs.append(("S_fixed_parent_two_clocks", task, epoch, "scale_start"))
        if phase == "history" and task in ("T02","T04","T05"):
            prior = {"T02":"H0","T04":"H1","T05":"H2"}[task]
            refs.append(("P6_minus_P5",prior,epoch,phase))
        if phase == "history" and task in ("H1","H2","T04","T05","T07","T08") and epoch == 175 and b["probe_set"] != "stress":
            refs.append(("late_minus_middle",task,50,phase))
        if phase == "history" and task == "T05" and epoch == 50:
            refs.append(("D01_historical",task,5,phase))
        if phase == "mid_fresh":
            refs.append(("D01_fresh_decoder",task,5,"early_fresh"))
        for family,source,step,stage in refs:
            a = index[b["seed"],source,step,stage,b["step"],b["domain"]]
            require(a["arm"] == b["arm"] and a["reference"] == b["reference"], "Unmatched contrast")
            meta = dict(comparison=family,seed=b["seed"],source_a=source,source_b=task,epoch_a=step,epoch_b=epoch,
                        phase_a=stage,phase_b=phase,arm=b["arm"],probe_set=b["probe_set"],domain=b["domain"])
            delta = {k:None if a[k] is None or b[k] is None else b[k]-a[k] for k in fields}
            pairs.append(dict(**meta,step=b["step"],rate_a=a["rate"],rate_b=b["rate"],
                              denominator_a=a["denominator"],denominator_b=b["denominator"],**delta))
    require(pairs, "No predeclared same-batch evidence")
    bins = defaultdict(list)
    for pair in pairs:
        bins[tuple((k,pair[k]) for k in group_columns)].append(pair)
    summary = [dict(**dict(k),n=len(items),**describe(items,fields)) for k,items in sorted(bins.items())]
    return pairs, summary


def format_tables(observations):
    detail, classes = probe_rows(observations)
    matches, matched = compare(detail)
    tables = dict(probes=detail,domain_summary=groups(detail),same_batch=matches,same_batch_summary=matched)
    if classes:
        tables["u2060_classes"] = classes
    return tables


def encoded(rows):
    require(rows, "Empty A02 readout")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def publish(inputs, kind, out):
    paths = [Path(x).absolute() for x in inputs]
    out = Path(out).absolute()
    for p in [*paths,out]:
        require(p.resolve() == p and not {"test","tests","val","testing",".."} & {s.lower() for s in p.parts},
                "Unexpected A02 evidence location")
    require(len(paths) == 2 and len(set(paths)) == 2 and all(
            p.name == "A02.json" and p.is_file() and not out.is_relative_to(p.parent) for p in paths)
            and not out.exists(), "Need two separate sealed A02 inputs and a new output directory")
    gate = reduce.reduce(paths,kind)
    rows = []
    for path in paths:
        info, observations = reduce.read(path,kind)
        source = gate["inputs"][str(info["seed"])]
        require(source["receipt"] == sha256(path) and source["probes"] == info["probes"]
                and source["spec"] == info["spec"], "Changed A02 input")
        rows.extend(observations)
    rows.sort(key=lambda x: x["seed"])
    require(len(rows) == gate["observations"] == (94 if kind == "history" else 20), "A02 grid size")
    tables = format_tables(rows)
    require(len(tables["probes"]) == len(rows)*3 and len(tables.get("u2060_classes",[])) ==
            (8*6*3 if kind == "history" else 0), "Incomplete A02 summary")
    if kind == "calibration":
        # Only the gradient ratio rescales linearly; virtual Clip10/AdamW projections remain at weight 8.
        gate_table = []
        for g in gate["groups"]:
            valid = [x for x in g["ratios"] if x is not None]
            gate_table.append(dict(seed=g["seed"], phase=g["phase"], domain=g["domain"],
                                   eligible=len(valid), total=len(g["steps"]), median_at_8=g["median"],
                                   implied_median_at_lambda=g["median"]*gate["lambda"]/8))
        tables["calibration"] = gate_table
        decision = {"R":gate["R"],"lambda":gate["lambda"]}
    else:
        decision = dict(window=gate["window"], quality_gate_required=gate["quality_gate_required"],
                        evidence=[dict(family=v["family"],enough=v["enough"],early_harm=v["early_harm"],
                                       mid_qualified=v["mid_qualified"],early_fraction=v["probes"][0]["harm_fraction"],
                                       middle_fraction=v["probes"][1]["harm_fraction"]) for v in gate["evidence"]])
    report = dict(schema="P7_A02_READOUT_V1",status="PASS_A02_READOUT",kind=kind,gate_status=gate["status"],
                  decision=decision,inputs=gate["inputs"],observations=len(rows),gate_digest=digest(gate),
                  code=sha256(Path(__file__)),reducer=gate["reducer"],probe_code=gate["code"],
                  TRAIN_only=True,VAL=0,TEST=0,formal_updates=0,
                  cautions=["CORRELATED_BATCH_DOMAINS","FIXED_TRAIN_PROBES","VIRTUAL_ADAMW_ONLY",
                            "NONPOSITIVE_REFERENCE_EXCLUDED_FROM_RELATIVE_LOSS",
                            "NO_AP_ESTIMATE","NO_CAUSAL_IDENTIFICATION"],tables={})
    payloads = {k:encoded(v) for k,v in tables.items()}
    require(reduce.reduce(paths,kind) == gate, "A02 inputs changed while aggregating")
    out.mkdir(parents=True,exist_ok=False)
    for k,data in payloads.items():
        path = out/(k+".csv")
        with path.open("xb") as f:
            f.write(data)
        require(path.read_bytes() == data, "A02 public readback")
        report["tables"][k] = dict(rows=len(tables[k]),sha256=sha256(path))
    return write_json_exclusive(out/"SUMMARY.json",report)["sha256"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",required=True,choices=("history","calibration"))
    p.add_argument("--inputs",nargs=2,required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    print("PASS_A02_READOUT",args.kind,publish(args.inputs,args.kind,args.out))


if __name__ == "__main__":
    main()
