"""Offline P7 A02 verification and preregistered common S scale / D01 window."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .a02 import COMMON, STRESS, SEED142, program
from .inputs import CHECKPOINTS, PACKETS, SEEDS, key_for
from .state import weights

CAL_CLOCKS = ("scale_start", "scale_end")
CAL_DOMAINS = ("backbone", "p3")
D_DOMAINS = ("p3", "proto_cv2")


def read(path, kind):
    path = Path(path)
    info = json.loads(path.read_bytes())
    seed, mode = info["seed"], info["mode"]
    jobs = program(seed, mode)
    start, probes = path.parent/"START.json", path.parent/"probes.jsonl"
    require(seed in SEEDS and mode in ("full", kind) and info["schema"] == "P7_A02_V1"
            and info["status"] == "PASS_A02_PROBES" and info["program"] == digest(jobs)
            and info["start_sha256"] == sha256(start) and info["probes"] == sha256(probes)
            and info["formal_updates"] == info["VAL"] == info["TEST"] == 0
            and not any(info["guard"].values()), "Unverified A02 receipt")
    hdr = json.loads(start.read_bytes())
    require(hdr and all(info[k] == v for k,v in hdr.items()), "A02 launch changed")
    expected = [(k,a,p,u) for k,a,p,ids in jobs for u in ids]
    rows = [json.loads(line) for line in probes.read_bytes().splitlines()]
    require(len(rows) == len(expected) == info["runs"], "Incomplete A02 receipt")
    for row,(key,arm,phase,u) in zip(rows, expected, strict=True):
        source = row["source"]
        clock = 199 if phase == "scale_end" else source["epoch"]
        require((key,arm,phase,u) == (source["parent"],row["arm"],row["phase"],row["step"])
                and row["seed"] == seed and row["packet"] == PACKETS[u] == hdr["packets"][str(u)]
                and row["live_updates"] == row["vjp_residual"] == 0
                and source["sha256"] == CHECKPOINTS[key] and source["epoch"] == int(key[-6:-3])
                and source["step"] == source["epoch"]*21 and row["criterion"]["updates"] == clock
                and row["weights"]["o2m"] == row["criterion"]["o2m"] == weights(clock)
                and row["weights"]["o2o"] == row["criterion"]["o2o"] == 1.-weights(clock)
                and row["weights"]["supcon"] == (0 if arm == "j0" else 8)
                and row["weights"]["pcss"] == (24 if arm == "pcss" else 0)
                and row["active"] == (arm == "pcss")
                and row["n_bn_unchanged"] is (True if arm == "pcss" else None), "A02 probe drift")
        digest(row)  # Reject any nonfinite scalar.
    return info, [row for row in rows if (row["phase"] in CAL_CLOCKS) == (kind == "calibration")]


def aggregate(groups):
    expected = [(str(s), p, d) for s in SEEDS for p in CAL_CLOCKS for d in CAL_DOMAINS]
    require([(g["seed"],g["phase"],g["domain"]) for g in groups] == expected, "Incomplete S calibration grid")
    medians = []
    for g in groups:
        ids = COMMON+STRESS if int(g["seed"]) == 42 else SEED142
        values = [x for x in g["ratios"] if x is not None]
        require(g["steps"] == list(ids) and len(g["ratios"]) == len(ids) and len(values) >= 3
                and all(math.isfinite(x) and x > 0 for x in values) and g["median"] == median(values),
                "Each S calibration cell needs >=3 positive finite observations and its exact median")
        medians.append(g["median"])
    maximum = max(medians)
    return maximum, 8.*min(1., .25/maximum)


def calibrate(rows):
    groups, starts = [], {}
    for seed in SEEDS:
        key = key_for(seed)
        matched = [r for r in rows if r["seed"] == seed]
        first = matched[0]
        require(first["source"]["parent"] == key and first["projection"]
                and all(r["source"] == first["source"] and r["projection"] == first["projection"]
                        for r in matched), "S start differs")
        starts[str(seed)] = dict(source=first["source"],projection=first["projection"])
        for phase in CAL_CLOCKS:
            observations = [r for r in matched if r["phase"] == phase]
            for name in CAL_DOMAINS:
                ratios = []
                for row in observations:
                    x = row["domains"][name]
                    native, sup = x["l2"]["native"], x["l2"]["supcon"]
                    ratio = None if native <= 1e-12 else 8.*sup/native
                    require(x["weighted_over_native"]["supcon"] == ratio, "SupCon ratio identity")
                    ratios.append(ratio if ratio and ratio > 0 else None)
                valid = [x for x in ratios if x is not None]
                require(len(valid) >= 3, f"Insufficient S probes for {seed} {phase} {name}")
                groups.append(dict(seed=str(seed),phase=phase,domain=name,steps=[r["step"] for r in observations],
                                   ratios=ratios,median=median(valid)))
    maximum, value = aggregate(groups)
    return {"status":"PASS_S_CALIBRATION","starts":starts,"groups":groups,"R":maximum,"lambda":value}


def verify_gate(gate):
    require(gate["status"] == "PASS_S_CALIBRATION" and gate["schema"] == "P7_A02_GATE_V1"
            and set(gate["inputs"]) == set(gate["starts"]) == {"42","142"}
            and (gate["R"],gate["lambda"]) == aggregate(gate["groups"]), "S scale recheck")
    for seed in SEEDS:
        record = gate["starts"][str(seed)]
        require(record["source"]["parent"] == key_for(seed)
                and record["source"]["sha256"] == CHECKPOINTS[key_for(seed)] and record["projection"],
                "S start recheck")
    return gate["lambda"]


def window(rows):
    """Only predeclared Seed42 contrasts drive D01 timing. Never rank by AP."""
    evidence = []
    for family, pair in (
        ("historical", (("T05/E005.pt","history"),("T05/E050.pt","history"))),
        ("fresh", (("T04/E005.pt","early_fresh"),("T04/E040.pt","mid_fresh"))),
    ):
        probes = []
        for key, phase in pair:
            obs = [r for r in rows if r["source"]["parent"] == key and r["phase"] == phase and r["step"] in COMMON]
            require(tuple(r["step"] for r in obs) == COMMON, "Missing preregistered D01 batch")
            losses = {name: [r["contrasts"][name]["descent_loss"] for r in obs] for name in D_DOMAINS}
            probes.append(dict(parent=key,phase=phase,losses=losses))
        valid = [i for i in range(len(COMMON)) if all(
            p["losses"][d][i] is not None for p in probes for d in D_DOMAINS)]
        for probe in probes:
            vals = {d:[probe["losses"][d][i] for i in valid] for d in D_DOMAINS}
            probe["medians"] = {d:median(v) if valid else None for d,v in vals.items()}
            probe["harm_fraction"] = (sum(x>=.25 for v in vals.values() for x in v)/(2*len(valid))
                                      if valid else None)
        first, second = probes
        enough = len(valid) == len(COMMON)
        harmful = enough and first["harm_fraction"] >= .5
        qualifies = harmful and second["harm_fraction"] < .25 and all(
            second["medians"][d] <= first["medians"][d] for d in D_DOMAINS)
        evidence.append(dict(family=family,valid_steps=[COMMON[i] for i in valid],probes=probes,
                             enough=enough,early_harm=harmful,mid_qualified=qualifies))
    if all(e["mid_qualified"] for e in evidence):
        choice = [41,120]
    elif not all(e["enough"] for e in evidence) or any(e["early_harm"] for e in evidence):
        choice = None
    else:
        choice = [1,80]
    return dict(status="D01_WINDOW" if choice else "HOLD_D01_REVIEW", window=choice,
                evidence=evidence,quality_gate_required=True)


def reduce(paths, kind):
    inputs, rows = {}, []
    implementation = None
    for path in paths:
        info, observations = read(path, kind)
        seed = str(info["seed"])
        run = digest([info["code"],info["p5"]])
        require(seed not in inputs and (implementation is None or implementation == run),
                "Duplicate seed or different A02 code")
        implementation = run
        inputs[seed] = dict(receipt=sha256(path),probes=info["probes"],spec=info["spec"])
        rows.extend(observations)
    require(set(inputs) == {"42","142"}, "A02 requires both seeds")
    result = calibrate(rows) if kind == "calibration" else window(rows)
    result.update(schema="P7_A02_GATE_V1",kind=kind,inputs=inputs,code=implementation,
                  reducer=sha256(Path(__file__)),observations=len(rows),formal_updates=0)
    if kind == "calibration":
        verify_gate(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path,nargs=2,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--kind",choices=("calibration","history"),default="calibration")
    args = parser.parse_args()
    result = reduce(args.inputs,args.kind)
    receipt = write_json_exclusive(args.out, result)
    print(result["status"],result.get("lambda",result.get("window")),receipt["sha256"])


if __name__ == "__main__":
    main()
