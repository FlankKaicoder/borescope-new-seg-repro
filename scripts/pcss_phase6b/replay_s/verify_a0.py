"""Windows-only evidence audit of the A0 H200 replays and the Phase 5 R3 COCO control."""
import argparse
import gzip
from collections import Counter
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import tarfile

from scripts.pcss_phase6b.analysis import compare, fairness, reduce
from scripts.pcss_phase6b.analysis.common import outdir, safe, save_json, spans
from scripts.pcss_phase6b.b02.history import table as csv_out
from scripts.pcss_phase6b.b04.audit import read_shard
from scripts.pcss_phase6b.b04.evidence import (COVERAGE, GEOM, PACK, ROOT, ROUND, SEEDS, checked, frozen, table)
from tools.exp18 import data
from tools.exp18.common import digest, require, sha256
from tools.pcss_phase4.replay_common import trace_signatures
from tools.pcss_v04 import pilot_report as pilot
from .checks import PROOFS
from .historical_prefix import PINS
from .ledger import read_manifest, read_member
from .paired_h200 import _record
from .runtime import check_original

PINS_A0 = {42:"65f44b4939fd73293764f6887c32923ebfa2c6753d5b9215ecd350e05d47d4fc",
           142:"f2bf99c503f213045d4acc0e1109d5357bba40e72ea35d7d1c2b1f8ac4ccc6a2"}
R3 = "154d70b99705961d459f1ad1cc134e4faf1a739fa695d25bde40be1e544fbda7"
INITIAL = "2e0c3bea5ab2102840714eb185e70aece387829655842c63891a9eb24e0a4441"
RESTORED = "9c31ad268d574842ba80928d81c71db8e85e3db3840fdc032008b0ec8badb011"
T01 = "6fd5558e089ef00b676d47ffe2141c496bccb8ae7893e9e59aaf2a26617232af"
EPOCHS = range(5,201,5)


def bridge(exp18, seed):
    audit = ROOT/"results/pcss_phase6b/b04"/f"a0_seed{seed}"/"audit.json"
    pins = json.loads(audit.read_bytes())["source"]["shard_pass_sha256"]
    records = {}
    for part in range(1,5):
        shard, _, pin = read_shard(exp18/ROUND/"b04/bridge", seed, part)
        require(pin==pins[str(part)], "Unbound historical geometry")
        for batch in shard:
            require(batch["step"] not in records, "Repeated geometry")
            records[batch["step"]] = batch
    require(sorted(records)==list(range(1,4201)), "Missing historical geometry")
    return records


def replay(exp18, seed):
    path = exp18/ROUND/"b02"/f"rs_a0_{seed}_merged01"
    header = read_manifest(path, PINS_A0[seed])
    cfg = header["configuration"]
    require(header["seed"]==cfg["matching"]["seed"]==seed and header["recipe"]=="A0"
            and cfg["augmentation"]==data.AUGMENTATION and cfg["native_sha256"]==data.NATIVE_IDENTITY_SHA256
            and cfg["catalogue_sha256"]==data.MANIFEST_SHA256 and cfg["train_list_sha256"]==data.TRAIN_LIST_SHA256
            and cfg["runtime_config_sha256"]==data.RUNTIME_CONFIG_SHA256
            and (cfg["horizon"],cfg["batch"],cfg["nbs"],cfg["workers"],cfg["imgsz"],cfg["mask_ratio"],
                 cfg["overlap_mask"])==(200,32,32,2,640,4,True), "Not a frozen native A0 replay")
    sample = json.loads(checked(exp18/ROUND/"replay_s"/f"rs_a0_{seed}_proof01.json",PROOFS["A0",seed]))
    require(len(sample)==3 and {r["mode"] for r in sample}=={"native","baseline","identity"}
            and all(r["manifest"] in header["shards"] and r["seed"]==seed and r["recipe"]=="A0"
                    and not any(r["guard"].values()) for r in sample), "Unbound E1 probe")
    geo = table(exp18/COVERAGE/"analysis-r3/train_geometry_exposures.csv", GEOM)
    lookup = {x["polygon_id"]:x for x in geo if x["trusted"]=="True"}
    population = Counter(x["image_id"] for x in geo)
    require(len(geo)==1266 and len(lookup)==521 and len(population)==668, "Unexpected TRAIN population")
    old, prior = frozen(exp18,seed), bridge(exp18,seed)
    pairs, batches, epochs = [], [], []
    total, covered = Counter(), set()
    for entry in header["epochs"]:
        e = entry["epoch"]
        current = read_member(path,header,entry)
        require({s[0] for row in current for s in row["slots"]}==population.keys(), "Changed image membership")
        counts = Counter()
        for row in current:
            item = next(old)
            check_original(row,item,seed,"A0")
            n, b = row["native"], row["b04"]
            step = n["step"]
            if seed==42:
                traces = item["traces"]
                g, h = zip(*(trace_signatures(t) for t in traces),strict=True)
                require(digest(g)==row["geometry_sha256"] and digest(h)==row["hsv_sha256"]
                        and [x[1] for x in row["slots"]]==[t["trace_sha256"] for t in traces]
                        and [x["polygon_id"] for x in item["matching"]["selected_candidates"]]==b["historical"],
                        "Historical seed 42 transforms or selection")
                slots = len(item["N_replay"])
            else:
                slots = item["auxiliary"]["normal_images"]
            ref = prior.pop(step)
            ids = [s[0] for s in row["slots"]]
            require(b["slots"]==slots and all(b[k]==v for k,v in ref.items())
                    and n["raw_targets"]==sum(population[x] for x in ids), "A/N or candidate drift")
            rec = _record(n,b,lookup,ids)
            counts.update(rec)
            covered.update(b["historical"])
            batches.append(dict(step=step,roi=rec["roi"],n=slots,images=n["images"]))
            pairs.append([n["augmented_tensors_sha256"],row["trace_sha256"]])
        require(counts["n"]==entry["n_images"] and all(counts[k]==entry[k] for k in ("augmented","candidates","roi")),
                "Epoch budget mismatch")
        total.update(counts)
        epochs.append(dict(seed=seed,epoch=e,**counts,native_and_trace_sha256=digest(pairs[-21:])))
    require(len(pairs)==4200 and next(old,None) is None and not prior
            and all(x["native_digest"]==digest(pairs[:21]) for x in sample)
            and (total["candidates"],total["roi"],total["n"],total["active"],len(covered))==SEEDS[seed],
            "Incomplete replay, historical count or E1 disagreement")
    peaks = {k:max(batches,key=lambda v:(v[k],v[other])) for k,other in (("n","roi"),("roi","n"))}
    result = dict(seed=seed,recipe="A0",scope="TRAIN",manifest=PINS_A0[seed],recipe_sha256=header["recipe_sha256"],
                  historical_archive_sha256=PACK[seed][1],code_sha256=digest(header["code"]),steps=len(pairs),
                  native_and_trace_sha256=digest(pairs),counts=total,unique_selected=len(covered),
                  original_peaks=peaks,guard=header["guard"],member_bytes=sum(e["bytes"] for e in header["epochs"]))
    return result,epochs,pairs


def history(exp18):
    """Read only R3 J0 training records and scheduled one-to-many VAL receipts, without loading weights."""
    root = exp18/"pcss-phase5-yolo26-seed42-20261210/run-03/formal-j0"
    proof = json.loads(checked(root/"VERIFIED.json",R3))
    require(proof["status"]=="VERIFIED" and proof["seed"]==42 and proof["stage"]=="formal"
            and proof["arm"]=="j0" and proof["checkpoint_pt_members"]==41, "R3 receipt")
    cfg = json.loads(checked(root/"run-controls/CONFIG.json",proof["run_control_sha256"]["CONFIG.json"]))
    ledger = checked(root/"REMOTE_SHA256SUMS",proof["remote_member_manifest_sha256"])
    pins = {name:pin for pin,name in (line.split("  ",1) for line in ledger.decode().splitlines())}
    require(len(pins)==proof["member_count"] and pins["j0/steps.jsonl"]==PINS["j0","formal"][1], "R3 members")
    need = {"j0/"+v for v in ("START.json","DONE.json","steps.jsonl","epochs.jsonl")}
    need.update(f"j0/checkpoints/E{e:03d}.receipt.json" for e in (0,*EPOCHS))
    for e in EPOCHS:
        need.add(f"j0/val/epoch_{e:03d}.json")
        need.update(f"j0/val/{prefix}_{e:03d}_{k}.json" for k in pilot.JOBS for prefix in ("begin","validation"))
    require(len(need)==405 and need<=pins.keys(), "R3 inputs")
    archive = safe(root/"evidence.tar.gz")
    require(archive.stat().st_size==proof["archive_bytes"] and sha256(archive)==proof["sha256"], "R3 archive")
    files = {}
    with gzip.open(archive,"rb") as stream,tarfile.open(fileobj=stream,mode="r|",bufsize=2**20) as tar:
        for member in tar:
            if member.name not in need:
                continue
            require(member.isfile() and member.name not in files, "Unexpected historical member")
            raw = tar.extractfile(member).read()
            require(hash_bytes(raw).hexdigest()==pins[member.name], "Historical member changed")
            files[member.name] = raw
    require(files.keys()==need, "Missing evidence")
    return proof,cfg,pins,files


def inspect_val(exp18, start, done, pins, files):
    epochs = [json.loads(line) for line in files["j0/epochs.jsonl"].splitlines()]
    require(len(epochs)==200, "Epoch count")
    observed, jobs, settings, metrics = {}, {}, {}, []
    e0 = start["e0_checkpoint"]
    for e,event in enumerate([dict(checkpoint=e0,epoch=0,step=0),*epochs]):
        require(event["epoch"]==e and event["step"]==21*e, "Epoch clock")
        if e%5:
            require(not event.get("checkpoint") and not event.get("val"), "Extra scheduled boundary")
            continue
        ck = event["checkpoint"]
        pilot.validate_checkpoint(ck,None,epoch=e,verify_binary=False)
        require(ck["criterion_state_sha256"]==digest(fairness.gains(e))
                and ck["policy_sha256"]==e0["policy_sha256"]
                and ck==json.loads(files[f"j0/checkpoints/E{e:03d}.receipt.json"])
                and ck["sha256"]==pins[f"j0/checkpoints/E{e:03d}.pt"], "Checkpoint receipt or clock")
        if e==0:
            continue
        refs = event["val"]
        require(set(refs)==set(pilot.JOBS) and json.loads(files[f"j0/val/epoch_{e:03d}.json"])==
                dict(epoch=e,checkpoint_sha256=ck["sha256"],split="VAL",jobs=refs), "Boundary jobs")
        jobs[e] = {}
        for job,ref in refs.items():
            name = f"{e:03d}_{job}.json"
            key = "j0/val/validation_"+name
            require(ref["file"]==key[3:] and ref["sha256"]==pins[key] and len(files[key])==ref["bytes"],
                    "Unbound validation")
            doc = json.loads(files[key])
            b = doc["binding"]
            require(b==json.loads(files["j0/val/begin_"+name]) and b["evaluator_sha256"]==fairness.val.EVALUATOR_SHA256
                    and b["val_files_sha256"]==fairness.val.VAL_FILES_SHA, "Evaluation identity")
            m = pilot.validate_val(doc,ck,e,job,start["bindings"])
            conf = digest(m["configuration"])
            require(settings.setdefault(job,conf)==conf, "VAL protocol changed")
            jobs[e][job] = dict(reference=ref,metrics=m)
            observed[e,job] = doc["evaluation_sha256"]
            metrics.append(reduce.summarize_metrics(m,*job.split("_"),e)[0])
    pilot.validate_endpoint(done["endpoint"],jobs,epochs)
    summary,best = spans(metrics)
    historical,choice = compare.ref_spans("j0")
    require(best==choice and all(a.keys()==b.keys() and all(a[k]==b[k] or
            (isinstance(a[k],float) and abs(a[k]-b[k])<=1e-12) for k in a)
            for a,b in zip(summary,historical,strict=True)), "R3 reference table differs")
    preflight = json.loads(checked(exp18/ROUND/"b06/engine02/VERIFIED.json",RESTORED))
    last = epochs[-1]["checkpoint"]
    proof = preflight["checkpoint"]
    require(preflight["status"]=="PASS" and preflight["optimizer_steps"]==preflight["TEST"]==0
            and preflight["evaluator"]==fairness.val.EVALUATOR_SHA256
            and proof["role_state_sha256"]==last["role_state_sha256"]
            and proof["checkpoint_sha256"]==preflight["predictions"]["checkpoint_sha256"]==last["sha256"]
            and proof["epoch"]==200 and proof["step"]==4200 and preflight["predictions"]["deep"]
            and preflight["receipts"]=={k:observed[200,k] for k in pilot.JOBS}, "E200 preflight replay")
    return dict(evaluator_sha256=preflight["evaluator"],val_files_sha256=fairness.val.VAL_FILES_SHA,
                evaluation=digest(settings),jobs=len(observed),best=best,ref_table_sha256=compare.REF_PIN,
                last_checkpoint=last["sha256"],restored_val_matches=4,restored_receipt_sha256=RESTORED,
                last_role_states=last["role_state_sha256"]),summary


def base_protocol(profile):
    # The old TRAIN profile gives all arms the PCSS budget. R3 J0 actual exposure must be zero.
    return {k:v for k,v in profile.items() if k not in (*fairness.BUDGET,"prefix","recipe")}


def critical_modules(policy):
    source = policy["implementation"]["modules"]
    keys = ("engine/initialize.py","engine/evaluation.py","replay_s/ledger.py","replay_s/produce.py",
            "replay_s/runtime.py","distill/prefix.py","b05/probe_backbones.py")
    return digest({k:source["scripts/pcss_phase6b/"+k] for k in keys})


def control(exp18, pairs):
    proof,cfg,pins,files = history(exp18)
    start,done = (json.loads(files["j0/"+name+".json"]) for name in ("START","DONE"))
    bind = start["bindings"]
    profile = cfg["profile"]
    t01 = json.loads(checked(exp18/ROUND/"c01/smoke01/j0/POLICY.json",T01))
    prior = json.loads(checked(exp18/ROUND/"b06/engine02/INITIAL.json",INITIAL))["42"]["j0"]
    require(cfg["optional"] is None and cfg["source_sha256"]==t01["implementation"]["runtime"]==bind["source_sha256"]
            and cfg["environment_sha256"]==t01["environment"]
            and cfg["replay_sha256"]==proof["run_control_sha256"]["REPLAY_PASS.json"]==bind["replay_summary_sha256"]
            and cfg["code_commit"]==start["code_commit"]==bind["code_commit"]
            and cfg["execution_id"]==bind["execution_id"]
            and digest(profile)==start["config_sha256"]==bind["config_sha256"]
            and proof["run_control_sha256"]["CONFIG.json"]==bind["approval_sha256"]
            and base_protocol(profile)==base_protocol(t01["config"]), "R3 profile or runtime changed")
    require(start["seed"]==bind["seed"]==done["seed"]==profile["seed"]==42
            and start["arm"]==bind["arm_id"]==done["arm"]=="j0"
            and start["stage"]==bind["stage"]==done["stage"]=="formal"
            and start["from_fresh_coco"] and start["coco_sha256"]==fairness.p5.COCO_SHA256
            and bind["prediction_view"]=="one_to_many" and start["evaluator_sha256"]==fairness.val.EVALUATOR_SHA256
            and start["native_adamw_signature_sha256"]==start["adamw_signature_sha256"]==fairness.ADAMW_NATIVE
            and start["initial_model_state_sha256"]==start["initial_native_state_sha256"]==fairness.NATIVE_42
            and set(start["e0_checkpoint"]["role_state_sha256"].values())=={fairness.NATIVE_42}
            and prior["prefix"] is None and all(start[k]==v for k,v in prior.items() if k not in ("decoder_seed","prefix","recipe"))
            and start["supcon_weight"]==start["pcss_weight"]==0 and not profile["test_authorized"],
            "R3 COCO J0 initialization")
    require(done["status"]=="TRAIN_COMPLETE" and done["started_at"]==start["started_at"]
            and done["effective_updates"]==len(pairs)==4200 and done["val_passes"]==160
            and done["TEST"]==done["amp_skips"]==0 and done["frozen_class_exposures"]==done["actual_class_exposures"]==[0]*6
            and all(done[k+"_sha256"]==pins[f"j0/{k}.jsonl"] for k in ("steps","epochs")), "Not a complete R3 control")
    for i,(raw,expected) in enumerate(zip(files["j0/steps.jsonl"].splitlines(),pairs,strict=True),1):
        row = json.loads(raw)
        require(fairness.training(row,i,start)[:2]==expected and row["ema_updates"]==i and row["adamw_calls"]==1
                and row["amp_skips"]==row["decoder_updates"]==0, f"R3 TRAIN or step mismatch at U{i}")
    verified,summary = inspect_val(exp18,start,done,pins,files)
    return dict(seed=42,recipe="A0",arm="j0",initialization="COCO",verified_sha256=R3,
                archive_sha256=proof["sha256"],checked_members=len(files),steps=4200,native_and_trace_sha256=digest(pairs),
                initial_native_sha256=fairness.NATIVE_42,adamw_sha256=fairness.ADAMW_NATIVE,
                runtime_sha256=cfg["source_sha256"],environment_sha256=cfg["environment_sha256"],
                phase6_control_modules_sha256=critical_modules(t01),
                profile_sha256=digest(base_protocol(profile)),preflight_initial_sha256=INITIAL,reference_policy_sha256=T01,
                steps_sha256=done["steps_sha256"],done_sha256=pins["j0/DONE.json"],**verified),summary


def compare_b05(candidate, old, pairs, prefix_pin):
    """Compare a future complete A0/42 J0 with its audited COCO control, independently of the new trio."""
    c = candidate["start"]
    p = candidate["policy"]
    require(c["recipe"]=="A0" and c["seed"]==42 and c["arm"]=="j0" and not c["from_fresh_coco"]
            and c["prefix"]["transfer_sha256"]==prefix_pin and c["prefix"]["retained_other_tensors"] is True
            and c["initial_native_state_sha256"]!=old["initial_native_sha256"]
            and c["native_adamw_signature_sha256"]==old["adamw_sha256"]
            and p["manifest"]==PINS_A0[42] and p["environment"]==old["environment_sha256"]
            and p["implementation"]["runtime"]==old["runtime_sha256"]
            and critical_modules(p)==old["phase6_control_modules_sha256"]
            and digest(base_protocol(p["config"]))==old["profile_sha256"]
            and candidate["evaluation"]==old["evaluation"] and [r[:2] for r in candidate["clock"]]==pairs,
            "A0/42 historical initialization contrast does not match")
    return dict(status="PASS_HISTORICAL_PAIR",prefix_sha256=prefix_pin,
                candidate=candidate["report"],control_done_sha256=old["done_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp18",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--b05-root",type=Path)
    parser.add_argument("--receipt-sha")
    parser.add_argument("--prefix-sha")
    args = parser.parse_args()
    exp18 = safe(args.exp18)
    require(bool(args.b05_root)==bool(args.receipt_sha)==bool(args.prefix_sha)
            and (not args.b05_root or (pilot.is_sha(args.receipt_sha) and pilot.is_sha(args.prefix_sha))),
            "B05 requires a recovered arm, VERIFIED.json SHA and independent prefix SHA")
    if args.out:
        require(not args.out.exists() and not args.out.absolute().is_relative_to(exp18)
                and (not args.b05_root or not args.out.absolute().is_relative_to(safe(args.b05_root))),
                "Use a fresh path outside input archives")
    schedules, epochs = [], []
    for seed in PINS_A0:
        info, rows, pairs = replay(exp18,seed)
        schedules.append(info)
        epochs.extend(rows)
        if seed==42:
            control_pairs = pairs
        print("Paired A0",seed,info["steps"],info["native_and_trace_sha256"],flush=True)
    require(schedules[0]["code_sha256"]==schedules[1]["code_sha256"] and control_pairs!=pairs,
            "Inconsistent generators or reused seed")
    r3,summary = control(exp18,control_pairs)
    comparison = None
    if args.b05_root:
        candidate = fairness.collect(safe(args.b05_root),"j0",args.receipt_sha)
        comparison = compare_b05(candidate,r3,control_pairs,args.prefix_sha)
    report = dict(status="PASS_A0_REPLAY_AND_R3_CONTROL",schedules=schedules,historical_j0=r3,b05_pair=comparison)
    if args.out:
        directory = outdir(args.out)
        csv_out(directory/"epochs.csv",epochs)
        csv_out(directory/"r3_j0_spans.csv",summary)
        save_json(directory/"PASS.json",report)
    print(report["status"],"J0",r3["steps"],"VAL",r3["jobs"],"B05",bool(comparison))


if __name__=="__main__":
    main()
