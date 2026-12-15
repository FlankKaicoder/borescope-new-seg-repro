"""Pure-Python paired F50 ledger audit, independent of model and dataset access."""
import argparse
import json
import math
from pathlib import Path

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .a02 import COMMON, STRESS, SEED142, program
from .finetune import SLOTS, UPDATES, clocks, point, stage_lr
from .inputs import CHECKPOINTS, PREFIX, REPLAY, SEEDS, key_for
from .reduce import CAL_CLOCKS, CAL_DOMAINS, aggregate, verify_gate, window
from .state import weights

# Each pin covers ordered (native batch, trace) pairs from T02 and T06 verified journals.
SUPPLY = {
    42:{
        1:"e57e3583d842da026c7741b64603a3caa308f725911fe545950ce01ce6cd2356",
        105:"3b8f2cf97b648f693784c51a18e045a0f3bae002abdfd38266723069fd210c49",
        1050:"a06d33a92734ebc9c1f6f6289502148ebad1892d8742dbb326d3759bfde45c1c",
        4200:"2475663720738ad9d499a3a4564f2be7be4aaf0a5f1777a93a76a47610f07b1b"},
    142:{
        1:"ba5e40149ea602a2d10a56a1aa399f92241952f473042b79f0b3539a9e7f0572",
        105:"18d8eac774817fdfcdec51c2c1c8b8c87de21b0f82c1fa0714ca33484c763f18",
        1050:"5877e5768f7846d5e4453949b7d86612f1e0106f505f5bfe0da1f1f71f233d87",
        4200:"609c4312261fcd692424e3c973d4c591c72a72ade720245a7c6ef0d5c68c033c"}
}


def gains(seed, closed):
    many = weights(SEEDS[seed][1]+closed)
    return dict(updates=closed,o2m=many,o2o=1.-many,o2m_copy=.8,final_o2m=.1,total=1.)


def rate_matches(rates, step):
    """Only allow the two adjacent binary64 cosine results across platforms."""
    expected = stage_lr(step)
    if rates == [expected]*3:
        return True
    if step <= 42 or step == UPDATES:
        return False
    value = math.cos(math.pi*(step-42)/(UPDATES-42))
    return any(rates == [.00005 + .000225*(1.+math.nextafter(value, toward))]*3
               for toward in (-math.inf, math.inf))


def verify_steps(task, steps, seed, value):
    expected_seed,arm = SLOTS[task]
    require(seed == expected_seed and len(steps) in (1,105,UPDATES), "Unexpected F50 length or seed")
    trace = digest([(s["native_batch_sha256"],s["trace_sha256"]) for s in steps])
    require(trace == SUPPLY[seed][len(steps)], "F50 changed native A or augmentation order")
    for i,s in enumerate(steps,1):
        scheduled = point(i)
        closed = scheduled["epoch"]-1
        ctr = clocks(seed,arm,i,value)
        criterion = gains(seed,closed)
        require(all(s[k]==scheduled[k] for k in ("step","epoch","batch_index","images"))
                and rate_matches(s["lr"],i)
                and s["stage_clocks"] == dict(**ctr,absolute_closed=SEEDS[seed][1]+closed)
                and s["criterion"] == criterion and s["loss_weights"] == dict(yolo=1.,supcon=ctr["aux"],pcss=0.)
                and s["amp_scale"] == s["adamw_calls"] == 1 and s["ema_updates"] == i
                and s["amp_skips"] == s["decoder_updates"] == s["normal_images"] == s["active_rois"] == 0
                and all(s[k] is None for k in ("matching_sha256","roi_target_sha256","n_replay_sha256","pcss_loss"))
                and (s["supcon_loss"] is None)==(arm=="j0") and 0 < s["postclip"]["joint"] <= 10.001,
                f"Invalid F50 update {task} U{i}")
        parts = s["native_loss_parts"]
        require(all(math.isclose(parts[x+"_weight"],criterion[x],abs_tol=1e-7) for x in ("o2m","o2o"))
                and math.isclose(s["loss"],s["yolo_loss"]+(s["supcon_loss"] or 0.)*ctr["aux"],
                                 rel_tol=2e-6,abs_tol=1e-6), "F50 joint loss identity")
        digest(s)
    return dict(task=task,updates=len(steps),native_trace=trace,last=steps[-1]["stage_clocks"])


def pair(directories, gate_path):
    gate = json.loads(gate_path.read_bytes())
    value = verify_gate(gate)
    records,reference = [],None
    for path in directories:
        def read(filename):
            return json.loads((path/filename).read_bytes())
        done,policy,start = read("DONE.json"),read("POLICY.json"),read("START.json")
        cfg = policy["config"]
        task = policy["task"]
        seed,arm = SLOTS[task]
        expected = gate["starts"][str(seed)]
        stage = start["p7_stage_identity"]
        require(start["arm"] == policy["arm"] == arm and start["seed"] == cfg["seed"] == seed
                and cfg["p7_task"] == stage["task"] == task and policy["manifest"] == REPLAY[seed][0]
                and policy["native_sha256"] == SUPPLY[seed][UPDATES] and cfg["prefix"] == dict(PREFIX,path=Path(PREFIX["path"]).as_posix())
                and cfg["recipe"]=="A0" and cfg["test_authorized"] is False
                and cfg["p7_stage"]["sha256"] == stage["gate"] == sha256(gate_path)
                and stage["start"]["sha256"] == CHECKPOINTS[key_for(seed)] and stage["fresh_ema"]
                and stage["initial_scale"] == 1 and stage["horizon"] == 50 and stage["calibration"] == value
                and start["initial_native_state_sha256"] == expected["source"]["source_master"]
                and start["initial_projection_sha256"] == (expected["projection"] if arm=="j1" else None)
                and start["initial_decoder_sha256"] is None and start["pcss_weight"] == 0,
                "Inconsistent F50 initialization")
        e0 = start["e0_checkpoint"]
        require(e0["role_state_sha256"]["MASTER"] == e0["role_state_sha256"]["EMA"]
                == start["initial_model_state_sha256"] and e0["criterion_state_sha256"] == digest(gains(seed,0))
                and sha256(path/"START.json")==done["start_sha256"] and done["policy_sha256"]==digest(policy)
                and sha256(path/"steps.jsonl")==done["steps_sha256"]
                and sha256(path/"epochs.jsonl")==done["epochs_sha256"] and done["status"]=="TRAIN_COMPLETE"
                and done["stage"]=="formal" and done["effective_updates"]==UPDATES and done["val_passes"]==40
                and done["amp_skips"]==done["TEST"]==0, "Unverified F50 closure")
        steps = [json.loads(x) for x in (path/"steps.jsonl").read_bytes().splitlines()]
        epochs = [json.loads(x) for x in (path/"epochs.jsonl").read_bytes().splitlines()]
        require(len(epochs)==50 and len(steps)==UPDATES, "Incomplete F50")
        for e,r in enumerate(epochs,1):
            require(e == r["epoch"] and r["step"] == e*21 and (e%5!=0 or (
                r["checkpoint"]["criterion_state_sha256"] == digest(gains(seed,e))
                and r["checkpoint"]["epoch"]==e and len(r["val"])==4)), "F50 receipt chronology")
        fixed = dict(seed=seed,master=start["initial_native_state_sha256"],moments=stage["native_moments"],
                     rng=start["post_native_cpu_rng_sha256"],evaluator=start["evaluator_sha256"],
                     source=stage["start"]["sha256"],manifest=policy["manifest"],gate=stage["gate"],
                     adamw=start["native_adamw_signature_sha256"],lr=digest([s["lr"] for s in steps]))
        if reference is None:
            reference = fixed
        require(fixed==reference,"Different native initialization, moments, data or evaluation protocol")
        records.append(dict(**verify_steps(task,steps,seed,value),done=sha256(path/"DONE.json")))
    require([r["task"] for r in records] in (["S01","S02"],["S03","S04"]), "Control then paired SupCon required")
    return dict(status="PASS_F50_PAIR_LEDGER",shared=reference,arms=records,scale=value)


def synthetic():
    rates = [stage_lr(s) for s in range(1,UPDATES+1)]
    require([rates[0],rates[41],rates[-1]] == [.0001,.0005,.00005]
            and all((a < b if u < 42 else a > b) for u,(a,b) in enumerate(zip(rates,rates[1:]),1)),
            "LR endpoints")
    for task,(seed,arm) in SLOTS.items():
        require(gains(seed,0)["o2m"] > .1 and gains(seed,50)["o2m"] == .1
                and gains(seed,199-SEEDS[seed][1])["o2m"] == .1, "Absolute E2E clock")
        for step in range(1,UPDATES+1):
            p = point(step)
            ctr = clocks(seed,arm,step,4.)
            require(rate_matches(p["lr"],step) and not rate_matches(p["lr"][:2],step)
                    and not rate_matches([rates[step-1]+1e-12]*3,step)
                    and not rate_matches([math.nextafter(rates[step-1],0.),*p["lr"][1:]],step),
                    "Incorrectly accepted changed optimizer groups")
            require(len(set(p["lr"])) == 1 and ctr["native"] == (3675 if seed==42 else 3780)+step
                    and ctr["aux"] == (4.*min(1.,step/105) if arm=="j1" else 0.)
                    and ctr["projection"] == (step if arm=="j1" else None) and ctr["ema"]==step, "F50 clocks")
    groups = []
    for seed,ids in ((42,COMMON+STRESS),(142,SEED142)):
        for phase in CAL_CLOCKS:
            for domain in CAL_DOMAINS:
                x = .5 if (seed,phase,domain)==(142,"scale_end","p3") else .1
                groups.append(dict(seed=str(seed),phase=phase,domain=domain,median=x,
                                   steps=list(ids),ratios=[x]*len(ids)))
    require(aggregate(groups)==(.5,4.),"Common S coefficient")
    groups[-1]["ratios"] = [.5,.5,None,None]
    try:
        aggregate(groups)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted <3 valid calibration probes")
    rows = [dict(source={"parent":k},phase=p,step=u,contrasts={d:{"descent_loss":x} for d in ("p3","proto_cv2")})
            for k,p,x in (("T05/E005.pt","history",.25),("T05/E050.pt","history",.1),
                          ("T04/E005.pt","early_fresh",.3),("T04/E040.pt","mid_fresh",.2)) for u in COMMON]
    require(window(rows)["window"]==[41,120],"Mid-window condition")
    rows[-1]["contrasts"]["p3"]["descent_loss"] = None
    require(window(rows)["window"] is None,"Missing evidence should hold")
    for r in rows:
        for v in r["contrasts"].values():
            v["descent_loss"] = 0.
    require(window(rows)["window"]==[1,80],"Early condition")
    counts = {kind:sum(len(ids) for seed in SEEDS for _,_,_,ids in program(seed,kind))
              for kind in ("calibration","history","full")}
    require(counts=={"calibration":20,"history":94,"full":114}, "Frozen roster")
    return dict(status="PASS_P7_STAGE_SYNTHETIC",ticks=4*UPDATES,probes=counts,models=0,formal_updates=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs",nargs=2,type=Path)
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.inputs:
        require(args.gate and args.out,"Need gate and output")
        print(write_json_exclusive(args.out,pair(args.inputs,args.gate))["sha256"])
    else:
        require(not args.gate and not args.out,"Synthetic audit takes no files")
        print(json.dumps(synthetic(),sort_keys=True))


if __name__ == "__main__":
    main()
