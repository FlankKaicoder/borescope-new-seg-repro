"""Verify one historical A0/42 J0 and two new formal COCO arms without creating a new J0 record."""
import argparse
from hashlib import sha256 as hasher
import json
from pathlib import Path

from scripts.pcss_phase6b.replay_s import verify_a0 as r3
from . import fairness as f
from .common import BASE, digest, outdir, read, require, safe, save_json, sha256

PUBLIC = BASE/"results/pcss_phase6b"
CONTROL = "7f9dd0b3ee1a7d2a752158d8630ad5febe836ab13766b2462a9d861cae6b14eb"
PREFIX = "e25974ffd62e2564e4bf4fb4de215d764ad008e8ccf107b3b58226bd17456eb9"
PLAN = {42:"2e0230544cc6e958606a73f315af5fa39acf5be0ef7e72717ced207585c3d433",
        142:"532bacb5e78b1bfd2f68707d484775eda88c200cbd46cae22b3ecdaaa4475c56"}


def public(name, pin):
    raw = safe(PUBLIC/name).read_bytes().replace(b"\r\n",b"\n")
    require(hasher(raw).hexdigest()==pin, "Published R3 evidence changed")
    return json.loads(raw)


def paths(work, seed):
    return (safe(work/f"b02/rs_a0_{seed}_merged01"),safe(work/f"b04/a0_seed{seed}_01/plan"))


def history(exp18, pairs):
    # control re-checks the entire archive digest and 405 selected historical members in memory once.
    old, _ = r3.control(exp18,pairs)
    require(old==public("b02/replay_a0/PASS.json",CONTROL)["historical_j0"]
            and old["jobs"]==160 and old["best"]==dict(MASTER=200,EMA=200), "Historical control changed")
    base = exp18/"pcss-phase5-yolo26-seed42-20261210/run-03/formal-j0"
    pins = json.loads(r3.checked(base/"VERIFIED.json",r3.R3))["run_control_sha256"]
    def receipt(name):
        return json.loads(r3.checked(base/"run-controls"/name,pins[name]))
    smoke, finish = receipt("SMOKE_PASS.json"),receipt("FORMAL_EXIT_j0.json")
    replay = receipt("REPLAY_PASS.json")
    prefix = public("b02/replay_s/historical_prefix.json",PREFIX)["arms"]["j0"]
    require(smoke["status"]==replay["status"]=="PASS" and smoke["seed"]==replay["seed"]==42
            and smoke["source_sha256"]==old["runtime_sha256"] and smoke["config_sha256"]==pins["CONFIG.json"]
            and smoke["test_accesses"]==replay["TEST"]==receipt("SMOKE_EXIT.json")["j0"]==finish["returncode"]==0
            and replay["steps"]==4200 and replay["epochs"]==200 and replay["TRAIN"]==dict(images=668,instances=1266)
            and finish["arm"]=="j0" and finish["status"]=="TRAIN_COMPLETE"
            and finish["terminal_sha256"]==old["done_sha256"] and prefix["steps"]==105,
            "R3 Smoke, replay or exit control")
    return dict(**old,origin="PHASE5_RUN03_FORMAL",smoke_done_sha256=smoke["arm_done_sha256"]["j0"],
                smoke_prefix=prefix,phase6_per_epoch_prediction_archives=False,
                analysis_reference_cases=["MASTER_BEST"],historical_case_epoch=200)


def match(rows, old, initial, pairs, recipe_pin):
    j1,pcss = rows
    require(len(pairs)==4200 and digest(pairs)==old["native_and_trace_sha256"]
            and j1["configuration"]==pcss["configuration"]
            and j1["start"]["initial_projection_sha256"]==pcss["start"]["initial_projection_sha256"]
            and j1["start"]["supcon_weight"]==pcss["start"]["supcon_weight"]==8, "New auxiliary controls differ")
    for record,arm in zip(rows,("j1","pcss"),strict=True):
        start,p = record["start"],record["policy"]
        require(start["arm"]==arm and start["seed"]==42 and start["recipe"]=="A0" and start["from_fresh_coco"]
                and start["prefix"] is p["config"]["prefix"] is None and p["manifest"]==r3.PINS_A0[42]
                and p["recipe_sha256"]==recipe_pin and p["plan_sha"]==(PLAN[42] if arm=="pcss" else None)
                and p["native_sha256"]==old["native_and_trace_sha256"] and [row[:2] for row in record["clock"]]==pairs,
                "Different seed, initialization, recipe, plan or native sequence")
        # INITIAL is a COCO tensor probe. Verify A0 separately from the probe's S augmentation settings.
        require(all(start[k]==v for k,v in initial[arm].items() if k!="recipe")
                and start["initial_native_state_sha256"]==old["initial_native_sha256"]
                and start["initial_native_sha256"]==initial["j0"]["initial_native_sha256"]
                and start["post_native_cpu_rng_sha256"]==initial["j0"]["post_native_cpu_rng_sha256"]
                and start["native_adamw_signature_sha256"]==old["adamw_sha256"]
                and p["environment"]==old["environment_sha256"] and p["implementation"]["runtime"]==old["runtime_sha256"]
                and r3.critical_modules(p)==old["phase6_control_modules_sha256"]
                and digest(r3.base_protocol(p["config"]))==old["profile_sha256"]
                and record["evaluation"]==old["evaluation"], "Changed E0, optimizer, runtime or evaluation")


def schedule(work, pcss):
    native, plan = paths(work,42)
    header = f.read_manifest(native,r3.PINS_A0[42])
    policy = read(plan/"SEALED.json")
    require(sha256(plan/"SEALED.json")==PLAN[42] and policy["native_sha256"]==header["configuration"]["native_sha256"]
            and policy["catalogue_sha256"]==header["configuration"]["catalogue_sha256"], "Wrong strict plan")
    pairs = []
    direct = 0
    for e,entry in enumerate(header["epochs"]):
        selections = f.plan_rows(plan,PLAN[42],e,header,r3.PINS_A0[42])
        for row,sel in zip(f.read_member(native,header,entry),selections,strict=True):
            pairs.append([row["native"]["augmented_tensors_sha256"],row["trace_sha256"]])
            actual = pcss["clock"][len(pairs)-1]
            b,classes,picked = row["b04"],sel["classes"],sel["selected"]
            keys = set(picked)
            cells = [c for c in b["candidates"] if c[0] in keys]
            require(sel["b04_sha256"]==row["b04_sha256"] and picked==[c[0] for c in cells]
                    and sel["target_sha256"]==[c[-1] for c in cells] and all(c[3]>0 and c[4]>0 and c[5]==0 for c in cells)
                    and len(classes)==7 and not classes[5] and len(picked)==sum(classes)==len(b["historical"])
                    and len({c[1] for c in cells})==b["slots"] and actual[2:4]==[classes[:5]+classes[6:],b["slots"]],
                    f"Changed strict exposure at U{len(pairs)}")
            if picked==b["historical"] or len(cells)==1:
                require(actual[4]==(b["target"] if picked==b["historical"] else cells[0][-1]), "ROI target drift")
                direct += 1
    cfg = header["configuration"]
    return pairs,dict(manifest=r3.PINS_A0[42],plan=PLAN[42],recipe_sha256=header["recipe_sha256"],
                      native_protocol=digest({**cfg,"seed":None,"matching":{**cfg["matching"],"seed":None}}),
                      selection_protocol=digest({k:policy[k] for k in ("schema","quality_sha256","prior_screen_sha256","floor")}),
                      review=policy["review_sha256"],directly_checked_target_batches=direct,
                      changed_multi_roi_batches=len(pairs)-direct)


def cross(first, second):
    old,rows = first["historical_j0"],first["new_arms"]
    if second:
        require(second["seed"]==142 and second["recipe"]=="A0" and second["initialization"]=="COCO"
                and second["manifest"]==r3.PINS_A0[142] and second["plan"]==PLAN[142]
                and all(first[k]==second[k] for k in ("native_protocol","selection_protocol","protocol","review"))
                and second["evaluation"]==old["evaluation"] and second["native_e0"]!=old["initial_native_sha256"]
                and second["native_inputs"]!=old["native_and_trace_sha256"]
                and [a["adamw_sha256"] for a in second["arms"]]==[old["adamw_sha256"],*[r["adamw_sha256"] for r in rows]],
                "Seed142 protocol differs")
    fresh = rows+(second["arms"] if second else [])
    require(len({a["task"] for a in fresh})==len(fresh) and len({a["done_sha256"] for a in fresh})==len(fresh),
            "Reused formal task or evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp18",type=Path,required=True)
    parser.add_argument("--arms",nargs=2,type=Path,required=True,metavar=("J1","PCSS"))
    parser.add_argument("--receipt-sha",nargs=2,required=True,metavar=("J1","PCSS"))
    parser.add_argument("--seed142",nargs=3,type=Path,metavar=("J0","J1","PCSS"))
    parser.add_argument("--seed142-sha",nargs=3,metavar=("J0","J1","PCSS"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    exp18 = safe(args.exp18)
    work = safe(exp18/r3.ROUND)
    inputs = [safe(p) for p in args.arms+(args.seed142 or [])]
    dest = args.out.absolute()
    require(bool(args.seed142)==bool(args.seed142_sha)
            and all(f.pilot.is_sha(k) for k in args.receipt_sha+(args.seed142_sha or []))
            and not dest.exists() and all(not dest.is_relative_to(p) for p in inputs+[exp18]),
            "Supply one SHA per formal arm and a fresh output outside the input archives")
    rows = [f.collect(path,arm,pin) for path,arm,pin in zip(inputs[:2],("j1","pcss"),args.receipt_sha,strict=True)]
    require(rows[1]["policy"]["plan_sha"]==PLAN[42], "Not the frozen A0 plan")
    pairs,metadata = schedule(work,rows[1])
    old = history(exp18,pairs)
    initial = json.loads(r3.checked(work/"b06/engine02/INITIAL.json",r3.INITIAL))["42"]
    match(rows,old,initial,pairs,metadata["recipe_sha256"])
    first = dict(**metadata,protocol=rows[0]["configuration"],historical_j0=old,new_arms=[r["report"] for r in rows])
    second = f.trio([*inputs[2:],*paths(work,142)],args.seed142_sha) if args.seed142 else None
    cross(first,second)
    report = dict(status="PASS_A0_HISTORICAL_CONTROL",seed42=first,seed142=second)
    save_json(outdir(dest)/"HISTORICAL_CONTROL.json",report)
    print(report["status"],"historical J0 plus",len(inputs),"new arms")


if __name__=="__main__":
    main()
