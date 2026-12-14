"""Check T01 Smoke's five production queues and the two U106 calls from TRAIN evidence only."""
import argparse
import json
from pathlib import Path

from scripts.pcss_phase6b.b04.evidence import ROUND
from tools.exp18.common import digest, require, write_json_exclusive
from .ledger import read_epoch, read_manifest, verified

RECEIPT = "6fc8d8af5c9cb137be0c479a02a6db9151920b2dfddf21c3fc35ef23d90ab669"
PIN = "c808cf2f69d45ab1bd9f68f9bda328a8adb0d98fa32a7e5d5b714d518d1f9dc9"


def verify(root):
    root = root / ROUND
    merged, gate = root / "b02/rs_s_42_merged01", root / "c01/smoke01/j0"
    header = read_manifest(merged,PIN)
    stamp = json.loads(verified(gate,"RECEIVED.json",RECEIPT).read_bytes())
    raw = verified(gate,"SHA256SUMS",stamp["inventory"]).read_bytes()
    pins = {row[66:]:row[:64] for row in raw.decode().splitlines()}
    require(stamp["task"]=="T01" and stamp["status"]=="PASS" and stamp["done_sha256"]==pins["DONE.json"],
            "Smoke receipt")

    def body(name):
        return verified(gate,name,pins[name]).read_bytes()

    policy, done, resume, pool, finished = [json.loads(body(name)) for name in
        ("POLICY.json","DONE.json","RESUME.json","run/s01/in/POOL.json","run/s01/FINISHED.json")]
    require(pool["manifest"]==policy["manifest"]==PIN and policy["recipe_sha256"]==header["recipe_sha256"]
            and digest(policy)==done["policy_sha256"] and finished["pool"]==pins["run/s01/in/POOL.json"]
            and not pool["cancelled"] and pool["workers"]==policy["workers"]==5 and pool["last_epoch"]==5
            and pool["arm"]==policy["arm"]==done["arm"]=="j0" and pool["seed"]==done["seed"]==42
            and policy["config"]["prefix"] is None and pool["recipe"]=="S" and not pool["plan_sha"]
            and done["effective_updates"]==105 and done["TEST"]==done["amp_skips"]==0, "Scope or policy")
    history = pool["history"]
    require(len(history)==7 and all(r["consumed"]==r["received"]==21 and r["epoch"]==i+1
            and r["reader"]==i and 0<r["peak_reserved_bytes"]<=pool["per_reader_tensor_bytes"]
            for i,r in enumerate(history[:5]))
            and all(r["independent_first"] and r["epoch"]==6 and r["consumed"]==r["received"]==1
                    for r in history[5:]), "Partial, duplicated or over-budget prefetch")
    old = [json.loads(x) for x in body("steps.jsonl").splitlines()]
    epochs = [json.loads(x) for x in body("epochs.jsonl").splitlines()]
    require(pins["steps.jsonl"]==done["steps_sha256"] and pins["epochs.jsonl"]==done["epochs_sha256"]
            and len(old)==105 and len(epochs)==5, "Training clock")
    clock = [row for e in range(6) for row in read_epoch(merged,PIN,e)]
    for i,(row,step) in enumerate(zip(clock[:105],old,strict=True),1):
        require(step["step"]==i==step["ema_updates"] and step["adamw_calls"]==1 and not step["amp_skips"]
                and step["native_batch_sha256"]==row["native"]["augmented_tensors_sha256"]
                and step["trace_sha256"]==row["trace_sha256"] and not step["normal_images"]
                and not step["selected_rois"], "J0 replay differs")
    following = resume["continuous"]
    require(pins["RESUME.json"]==done["resume_sha256"] and resume["status"]=="PASS"
            and resume["restored"]["step"]==105 and resume["restored"]["epoch"]==5
            and resume["restored"]["checkpoint_sha256"]==done["endpoint"]["checkpoint"]["sha256"]
            and following==resume["reloaded"] and following["batch"]==clock[105]["native"]["augmented_tensors_sha256"]
            and following["trace"]==clock[105]["trace_sha256"] and set(following["state"])==
            {"master","ema","optimizer","rng","scheduler","scaler","criterion","backend"}, "U106 recovery")
    return dict(task="T01", stage=stamp["stage"], arm="j0", seed=42, recipe="S", source_manifest_sha256=PIN,
                done_sha256=stamp["done_sha256"], resume_sha256=pins["RESUME.json"], pool_sha256=finished["pool"],
                stream_sha256=pool["stream_sha256"], prefetch_sha256=pool["prefetch_sha256"],
                credited_steps=len(old), additional_uncredited_U106_checks=2, U106_update_sha256=following["update"],
                matching_restored_state_sha256=digest(following["state"]), workers=5,
                sum_of_queue_reservation_peaks=sum(r["peak_reserved_bytes"] for r in history[:5]),
                tensor_budget_per_queue=pool["per_reader_tensor_bytes"], train_seconds=done["train_seconds"],
                input_and_train_seconds=sum(e["input_and_train_seconds"] for e in epochs),
                session_seconds=done["seconds"], status="PASS_TRAIN_REPLAY_ONLY")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp18",type=Path,required=True)
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    result = verify(args.exp18.absolute())
    print(json.dumps(result))
    if args.out:
        write_json_exclusive(args.out,result)
