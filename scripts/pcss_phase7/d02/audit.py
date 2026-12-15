"""Windows-only independent TRAIN schedule, exposure and post-upstream readout audit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.pcss_phase7.a01 import reduce as frozen, inputs
from scripts.pcss_phase7.a03 import consume
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from . import plan, recovery, transfer


def population(strict, qualification):
    wanted, admissible, roster = plan.independent(strict, qualification)
    # Re-evaluate the actual server selection method on the same pin-verified rows, without loading a model or images.
    q = consume.Qualification.__new__(consume.Qualification)
    q.seed, q.rows, q.cache = 42, roster, {}
    def reader(_folder, pin, epoch):
        return plan.read_plan_epoch(strict, pin, epoch)
    with patch.object(consume, "read_plan_epoch", reader):
        actual, summary = plan.schedule(q)
    require(wanted == actual and admissible == 3882, "Independent strict schedule mismatch")
    def empty(x):
        return hashlib.sha256(np.full((16, 16), x, dtype="<i8").tobytes()).hexdigest()
    bad = {empty(-100), empty(0)}
    require(not any(t in bad for s in wanted for t in s["targets"]), "Constant ignored or background target")
    exposures = [[len({roster[k]["source"] for k in s["keys"]}), q.selection(s["step"], "Q1")["classes"]]
                 for s in actual]
    n = sum(x[0] for x in exposures)
    a = sum(28 if s["step"] % 21 == 0 else 32 for s in actual)
    require((n, a) == (9844, 63640) and max(x[0] for x in exposures) == 15, "Input budgets")
    edited = [dict(wanted[0], keep=[]), *wanted[1:]]
    for wrong in (edited, wanted[1:], wanted[::-1]):
        try:
            plan.verify(wrong, roster)
        except ValueError:
            continue
        raise ValueError("Changed schedule accepted")
    return wanted, exposures, dict(eligible=admissible, positions=summary, A=a, potential_N=n,
                                  all_ignore=0, all_background=0, corruption_checks=3,
                                  independent_match=True, updates=0)


def schedule(n):
    if n <= 100:
        return 1e-4*n/100
    return 1e-6 + .5*(1.e-4-1.e-6)*(1+math.cos(math.pi*(n-100)/1900))


def verify_arm(task, folder, pin, wanted, exposures, summary):
    done = frozen.read(folder/"DONE.json", pin)
    policy = frozen.read(folder/"POLICY.json", done["document"])
    first = frozen.read(folder/"FIRST3.json", done["recovery"])
    require(done["status"] == "PASS_D02" and done["stage"] == "formal"
            and done["effective_updates"] == done["formal_updates"] == plan.N
            and done["task"] == policy["task"] == task and policy["stream"] == summary["positions"]
            and done["population"] == plan.PIN and done["VAL"] == done["TEST"] == 0
            and done["identity"] == policy["identity"] and not any(done["guard"].values())
            and done["policy"] == digest(policy) and policy["initial"] == plan.INITIAL
            and policy["weights"] == plan.WEIGHTS and policy["optimizer"] == "AdamW"
            and policy["trainable"] == list(transfer.ALLOWED)+["pcss_decoder."]
            and policy["strategy"] == ("A_only" if task == "D02AP" else "A_minus_stopgrad_N")
            and done["transfer"]["sha256"] == done["prefix"]
            and done["transfer"]["policy"] == done["policy"], "Upstream or policy identity")
    rows = [json.loads(x) for x in frozen.checked(folder/"steps.jsonl", done["steps"]).read_bytes().splitlines()]
    cohort = recovery.validate(rows, wanted, plan.N)
    require(done["population_actual"] == cohort and done["classes"] == plan.TOTAL
            and done["rois"] == sum(plan.TOTAL) and done["normal_used"] == (0 if task == "D02AP" else 9844)
            and done["first3_rows"] == first["rows"] == digest([recovery.fixed(r) for r in rows[:3]])
            and done["first3_state"] == first["state"], "Trace or smoke identity")
    for row, (n, histogram) in zip(rows, exposures, strict=True):
        require(row["normal_slots"] == n and row["labels"] == histogram
                and row["normal_used"] == (n if task == "D02NP" else 0)
                and abs(row["lr"]-schedule(row["update"])) < 1.e-16 and row["empty_foreground"] == 0
                and row["foreground"] > 0 and row["valid"] <= 256*row["rois"]
                and math.isclose(row["loss"], row["ce"]+row["dice"], rel_tol=1.e-6), "TRAIN trace mismatch")
    header = dict(task=task, source=pin, updates=len(rows), frames=summary["A"], normal=done["normal_used"],
                  rois=done["rois"], population=cohort, identity=done["identity"], prefix=done["prefix"],
                  valid_pixels=sum(r["valid"] for r in rows), foreground=sum(r["foreground"] for r in rows),
                  clipped=sum(r["grad"] > 10 for r in rows), update_seconds=sum(r["seconds"] for r in rows),
                  peak_allocated=max(r["allocated"] for r in rows), peak_reserved=max(r["reserved"] for r in rows))
    windows = []
    for end in range(100, plan.N+1, 100):
        block = rows[end-100:end]
        windows.append(dict(task=task, start=end-99, end=end, rois=sum(r["rois"] for r in block),
                       normal=sum(r["normal_used"] for r in block), clipped=sum(r["grad"] > 10 for r in block),
                       **{k: np.mean([r[k] for r in block]) for k in (
                           "loss", "ce", "dice", "grad", "first_grad", "p3_grad", "proto_grad", "decoder_grad")}))
    return header, windows, done


def readouts(root, pin, upstream, summary):
    proof = frozen.read(root/"DONE.json", pin)
    require(proof["status"] == "PASS_D02_READOUT" and proof["updates"] == proof["VAL"] == proof["TEST"] == 0
            and proof["split"] == "TRAIN" and proof["manifest"] == frozen.MANIFEST_PIN
            and proof["inputs"] == inputs.PROBE and not any(proof["guard"].values())
            and proof["population"] == plan.PIN and set(proof["layers"]) == set(frozen.LAYERS),
            "Frozen post-upstream probe required")
    tasks = proof["completed"]
    require(tasks and set(tasks) <= set(plan.TASKS), "Unrecognized readout")
    wanted, exposures, schedule_report = summary
    heads, windows, states, results, groups = [], [], [], [], []
    model = frozen.read(frozen.MANIFEST, frozen.MANIFEST_PIN)
    expected = {"COCO": inputs.PROBE["nano"], "T02_E000": model["checkpoints"]["T02/E000.pt"]["sha256"]}
    for task, target in tasks.items():
        header, trace, completed = verify_arm(task, upstream/task/"formal", target, wanted, exposures, schedule_report)
        require(proof["installed"][task] == completed["transfer"] and header["population"] == proof["actual"]
                and header["identity"] == proof["identity"], "Frozen transfer and upstream population differ")
        heads.append(header)
        windows.extend(trace)
        expected[task] = completed["prefix"]
    require(set(expected) == set(proof["states"]), "Probe state identities")
    roster = frozen.split(root)
    population = frozen.subsets(roster)
    values = {}
    for key, source in expected.items():
        detail = frozen.read(root/(key+".json"), proof["states"][key])
        require(detail["name"] == key and detail["file"] == source and detail["state"] == detail["frozen"]
                and (key != "T02_E000" or detail["state"] == plan.INITIAL), "Readout state identity")
        states.append({k: detail[k] for k in ("name", "state", "held_group_cosine", "held_cosine", "all_cosine")})
        cases = frozen.rows(root/("private_"+key+".csv"), detail["predictions"])
        require(len(cases) == 248*8, "Incomplete post-upstream readout")
        for layer in frozen.LAYERS:
            selected = [r for r in cases if r["layer"] == layer]
            main, stats, vals = frozen.summarize(key, layer, detail, selected, roster, population)
            results.append(main)
            groups.extend(stats)
            values[key, layer] = vals
    pairs = [("T02_E000", k, "P2000") for k in tasks]
    if len(tasks) == 2:
        pairs.append(("D02AP", "D02NP", "P2000"))
    effects = frozen.paired(values, roster, population, pairs)
    tables = dict(upstream=heads, windows=windows, states=states, probes=results, subsets=groups, paired=effects)
    return dict(status="PASS_D02_TRAIN_AUDIT", source=pin, formal=tasks, population=proof["actual"],
                valid_rois=248, fit_rois=1016, readout_groups=126, pairs=len(pairs), analyses=len(results),
                updates=plan.N*len(tasks), probe_seconds=proof["seconds"], probe_lease=proof["lease"],
                VAL=0, TEST=0), tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "qualification", "out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--probe", type=Path)
    cli.add_argument("--done-sha")
    cli.add_argument("--upstream", type=Path)
    args = cli.parse_args()
    root = inputs.safe(args.plan.absolute())
    qualification = inputs.safe(args.qualification.absolute())
    out = args.out.absolute()
    require(out.resolve() == out and not out.exists() and not out.is_relative_to(root)
            and not out.is_relative_to(qualification.parent), "Expected fresh, independent output")
    summary = population(root, qualification)
    if args.probe:
        probe = inputs.safe(args.probe.absolute())
        trained = inputs.safe(args.upstream.absolute())
        require(args.done_sha and not out.is_relative_to(probe) and not out.is_relative_to(trained),
                "Separate audit destination")
        result, tables = readouts(probe, args.done_sha, trained, summary)
        out.mkdir(parents=True)
        result["tables"] = {k: frozen.write(out/(k+".csv"), table) for k, table in tables.items()}
        dest = out/"AUDIT.json"
    else:
        require(not args.done_sha and not args.upstream, "L0 only")
        result = dict(status="PASS_D02_METADATA", **summary[-1])
        dest = out
    result["audit_source"] = sha256(Path(__file__))
    print("PASS", write_json_exclusive(dest, result)["sha256"])


if __name__ == "__main__":
    main()
