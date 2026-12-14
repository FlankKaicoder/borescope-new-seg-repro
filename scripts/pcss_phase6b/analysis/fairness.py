"""Offline fairness checks for one or two new Phase 6 H200 trios, without model execution."""
import argparse
import json
from pathlib import Path
import re

from scripts.pcss_phase6b.engine import evaluation as val
from scripts.pcss_phase6b.engine.initialize import (ADAMW_NATIVE, DECODER_42, NATIVE_42, POST_NATIVE_42,
                                                   PROJECTION_42, p5)
from scripts.pcss_phase6b.replay_s.ledger import read_manifest, read_member
from scripts.pcss_phase6b.replay_s.produce import plan_rows
from tools.exp18 import data
from tools.exp18.schedule import point
from tools.pcss_v04 import pilot_report as pilot
from .common import ARMS, digest, outdir, read, require, safe, save_json, sha256
from .reduce import inputs

BUDGET = ("frozen_class_exposures","frozen_normal_slots","frozen_active_aux_steps")
PAIRS = ("matching_sha256","roi_target_sha256","n_replay_sha256")
KEY_CODE = ("engine/initialize.py","engine/evaluation.py","replay_s/stream.py","replay_s/runtime.py",
            "replay_s/produce.py","replay_s/ledger.py","b04/adapter.py","b04/bridge.py")


def gains(closed):
    many = max(1.-closed/199,0.)*(.8-.1)+.1
    return dict(updates=closed,o2m=many,o2o=1.-many,o2m_copy=.8,final_o2m=.1,total=1.)


def protocol(start, policy, done):
    arm, seed, cfg, b = start["arm"], start["seed"], policy["config"], start["bindings"]
    require(policy["task"]==b["execution_id"] and re.fullmatch(r"T0[1-8]",policy["task"])
            and policy["arm"]==arm and b["source_sha256"]==digest(policy["implementation"])
            and b["code_commit"]==policy["code_commit"]==start["code_commit"]
            and b["replay_summary_sha256"]==policy["manifest"] and b["plan_sha256"]==policy["plan_sha"]
            and (policy["plan"] and pilot.is_sha(policy["plan_sha"]) if arm=="pcss" else
                 policy["plan"] is None and policy["plan_sha"] is None)
            and all(pilot.is_sha(policy[k]) for k in ("decision_sha256","environment","manifest","native_sha256","recipe_sha256")),
            "Run, source or input binding")
    require(policy["architecture"]=="yolo26n-seg" and policy["schedule"]=="H200"
            and seed==cfg["seed"]==cfg["decoder_seed"]==start["decoder_seed"]
            and cfg["recipe"]==start["recipe"] in ("S","A0") and cfg["test_authorized"] is False
            and cfg["formal_h200_authorized"] is True and tuple(cfg["arms_serial"])==ARMS
            and cfg["schedule_epochs"]==cfg["epochs_per_arm"]==200 and cfg["effective_updates_per_arm"]==4200
            and (cfg["batch_size"],cfg["last_batch_size"],cfg["batches_per_epoch"],cfg["native_images_per_epoch"],
                 cfg["imgsz"])==(32,28,21,668,640) and cfg["val_epochs"]==list(range(5,201,5))
            and tuple(cfg["val_jobs"])==pilot.JOBS and cfg["primary_view"]=="one_to_many"
            and (cfg["optimizer"],cfg["clip_global_norm"],cfg["amp_dtype"],cfg["amp_initial_scale"])==
                ("AdamW",10,"float16",1) and start["proto_fp32"] is cfg["proto_fp32"] is True
            and start["semantic_precision"]==cfg["semantic_precision"]==p5.SEMANTIC_FP32_POLICY
            and start["native_adamw_signature_sha256"]==ADAMW_NATIVE
            and start["coco_sha256"]==cfg["coco_sha256"]==p5.COCO_SHA256
            and cfg["class_weights_sha256"]==p5.CLASS_WEIGHTS_SHA256, "Baseline, optimizer or evaluation contract")
    e0 = start["e0_checkpoint"]
    pilot.validate_checkpoint(e0,None,epoch=0,verify_binary=False)
    model_policy = dict(arm=arm,supcon=cfg["supcon"],pcss=start["pcss_weight"],proto_fp32=True,
                        semantic_precision=start["semantic_precision"])
    require(e0["policy_sha256"]==digest(model_policy) and e0["criterion_state_sha256"]==digest(gains(0)),
            "E0 model policy or criterion")
    prefix = start["prefix"]
    require((prefix is None)==(cfg["prefix"] is None)==start["from_fresh_coco"]
            and (prefix is None or (prefix["retained_other_tensors"] is True and prefix["transferred_keys"]>0
                and prefix["transfer_sha256"]==cfg["prefix"]["sha256"] and all(pilot.is_sha(prefix[k]) for k in
                ("prefix_sha256","source_prefix_sha256","transfer_sha256")))), "Inconsistent COCO or B05 route")
    require(e0["role_state_sha256"]["MASTER"]==e0["role_state_sha256"]["EMA"]==start["initial_model_state_sha256"]
            and all(pilot.is_sha(start[k]) for k in ("initial_native_sha256","initial_native_state_sha256",
                "post_native_cpu_rng_sha256","adamw_signature_sha256"))
            and (arm!="j0" or (start["initial_model_state_sha256"]==start["initial_native_state_sha256"]
                and start["adamw_signature_sha256"]==ADAMW_NATIVE))
            and (pilot.is_sha(start["initial_projection_sha256"]) if arm!="j0" else start["initial_projection_sha256"] is None)
            and (pilot.is_sha(start["initial_decoder_sha256"]) if arm=="pcss" else start["initial_decoder_sha256"] is None)
            and start["initial_decoder_p3_sha256"] is None
            and start["auxiliary_state_tensors"]==dict(projection=0 if arm=="j0" else 4,decoder=4 if arm=="pcss" else 0)
            and start["supcon_weight"]==(0 if arm=="j0" else cfg["supcon"])
            and start["pcss_weight"]==cfg["arms"][arm]["proto_weight"]==(24 if arm=="pcss" else 0)
            and cfg["supcon"]==8, "E0, projection, decoder or arm weight")
    if seed==42:
        require((prefix or start["initial_native_state_sha256"]==NATIVE_42)
                and start["post_native_cpu_rng_sha256"]==POST_NATIVE_42
                and start["initial_projection_sha256"]==(None if arm=="j0" else PROJECTION_42)
                and start["initial_decoder_sha256"]==(DECODER_42 if arm=="pcss" else None), "Seed42 identity")
    require([cfg[k] for k in BUDGET]==[done["actual_class_exposures"],done["normal_slots"],done["active"]]
            and (0<done["active"]<=4200 if arm=="pcss" else not done["active"]), "Declared exposure budget")
    # Exclude physical paths, the seed, and arm-specific exposure counts only.
    common = {k:v for k,v in cfg.items() if k not in (*BUDGET,"seed","decoder_seed","prefix",
              "historical_exp18_checkout","environment","coco_path","class_weights_path")}
    code = policy["implementation"]
    keys = KEY_CODE + (("distill/prefix.py","b05/probe_backbones.py") if prefix else ())
    critical = {name:code["modules"]["scripts/pcss_phase6b/"+name] for name in keys}
    critical.update(runtime=code["runtime"],observer=code["modules"]["scripts/pcss_phase6/evaluation/replay.py"])
    require(all(pilot.is_sha(v) for v in critical.values()), "Source digest")
    return digest(dict(configuration=common,prefix=prefix,environment=policy["environment"],code=critical,
                       optimizer=start["native_adamw_signature_sha256"],architecture=policy["architecture"]))


def training(row, i, start):
    arm = start["arm"]
    schedule = point(i)
    criterion = gains(schedule["epoch"]-1)
    weights = dict(yolo=1.,supcon=start["supcon_weight"],pcss=start["pcss_weight"])
    cv2 = row["proto_cv2"]
    require(all(row[k]==schedule[k] for k in ("epoch","batch_index","images","lr","step"))
            and row["criterion"]==criterion and row["loss_weights"]==weights
            and cv2["step"]==i and row["amp_scale"]==cv2["gradient_scale_at_backward"]==2**((i-1)//2000)
            and row["gradient_diagnostic"] is None and (row["supcon_loss"] is None)==(arm=="j0")
            and (row["pcss_loss"] is None)==(arm!="pcss"), f"{arm} TRAIN clock or losses at U{i}")
    cls = row["class_exposures"]
    active = bool(sum(cls))
    require(len(cls)==6 and all(pilot.count(c) for c in cls) and cls==row["eligible_class_exposures"]
            ==row["selected_class_exposures"] and sum(cls)==row["active_rois"]==row["selected_rois"]
            and row["n_bn_unchanged"] is (True if active else None)
            and ([c["branch"] for c in cv2["cv2_calls"]]==(["A","N"] if active else ["A"]))
            and all(c["conv_fp32"]["dtype"]=="torch.float32" and c["conv_fp32"]["finite"]
                    and c["conv_fp32"]["shape"][0]==row["images" if c["branch"]=="A" else "normal_images"]
                    for c in cv2["cv2_calls"])
            and (0<row["normal_images"]<=min(sum(cls),row["images"]) if active else row["normal_images"]==0)
            and (all(pilot.is_sha(row[k]) for k in PAIRS) if arm=="pcss" else
                 not active and all(row[k] is None for k in PAIRS)), f"{arm} auxiliary routing at U{i}")
    return [row["native_batch_sha256"],row["trace_sha256"],cls,row["normal_images"],row["roi_target_sha256"]]


def evaluation(root, start, done, epochs):
    jobs, settings = {}, {}
    for event in epochs:
        e = event["epoch"]
        if e%5:
            require(not any(k in event for k in ("val","checkpoint","predictions")), "Extra evaluation boundary")
            continue
        checkpoint = event["checkpoint"]
        pilot.validate_checkpoint(checkpoint,root,epoch=e,verify_binary=False)
        require(checkpoint["policy_sha256"]==start["e0_checkpoint"]["policy_sha256"]
                and checkpoint["criterion_state_sha256"]==digest(gains(e)), "Checkpoint clock or policy")
        if start["stage"]=="formal":
            require(val.verify_epoch(root,e,deep=False)==event["predictions"], "Unbound VAL prediction archives")
        directory = root/"val"
        require(read(directory/f"epoch_{e:03d}.json")==dict(epoch=e,checkpoint_sha256=checkpoint["sha256"],
                split="VAL",jobs=event["val"]) and set(event["val"])==set(pilot.JOBS), "VAL cadence or marker")
        jobs[e] = {}
        for job,ref in event["val"].items():
            name = f"{e:03d}_{job}.json"
            path = safe(directory/("validation_"+name))
            require(ref["file"]=="val/"+path.name and ref["bytes"]==path.stat().st_size
                    and ref["sha256"]==sha256(path), "Unbound validation receipt")
            doc = read(path)
            b = doc["binding"]
            require(b==read(directory/("begin_"+name)) and b["evaluator_sha256"]==val.EVALUATOR_SHA256
                    and b["val_files_sha256"]==val.VAL_FILES_SHA, "Validation identity")
            m = pilot.validate_val(doc,checkpoint,e,job,start["bindings"])
            config = digest(m["configuration"])
            require(settings.setdefault(job,config)==config, "Evaluation configuration drift")
            jobs[e][job] = dict(reference=ref,metrics=m)
    pilot.validate_endpoint(done["endpoint"],jobs,epochs)
    return digest(settings)


def collect(root, expected, pin):
    recovered = read(root/"RECOVERY.json")
    require(recovered["arm"]==expected and recovered["files"]==525 and recovered["checkpoint_files_extracted"]==0
            and all(pilot.is_sha(recovered[k]) for k in ("receipt_sha256","archive_sha256","done_sha256"))
            and (pin is None or recovered["receipt_sha256"]==pin), "Wrong recovered archive")
    start, done, epochs, proof = inputs(root,False,recovered["done_sha256"])
    policy = read(root/"POLICY.json")
    require(proof["pinned"] and proof["policy_checked"] and start["arm"]==expected
            and recovered["task"]==policy["task"], "Missing bound Phase 6 formal arm")
    cfg = protocol(start,policy,done)
    evaluation_hash = evaluation(root,start,done,epochs)
    steps = safe(root/"steps.jsonl")
    require(sha256(steps)==done["steps_sha256"], "Changed journal")
    with steps.open("rb") as f:
        clock = [training(json.loads(raw),i,start) for i,raw in enumerate(f,1)]
    require(len(clock)==4200 and digest([r[:2] for r in clock])==policy["native_sha256"], "Re-read clock")
    report = dict(arm=expected,task=policy["task"],receipt_sha256=recovered["receipt_sha256"],
                  archive_sha256=recovered["archive_sha256"],decision_sha256=policy["decision_sha256"],
                  done_sha256=proof["done_sha256"],policy_sha256=done["policy_sha256"],
                  implementation_sha256=start["bindings"]["source_sha256"],adamw_sha256=start["adamw_signature_sha256"],
                  e0_sha256=start["initial_model_state_sha256"],projection=proof["projection"],
                  decoder=start["initial_decoder_sha256"],roi=proof["roi"],slots=proof["normal_slots"],active=proof["active"])
    return dict(start=start,policy=policy,clock=clock,configuration=cfg,evaluation=evaluation_hash,report=report)


def compare(rows):
    left, j1, j2 = rows
    p, start = left["policy"], left["start"]
    require([r["start"]["arm"] for r in rows]==list(ARMS) and all(
            r["configuration"]==left["configuration"] and r["evaluation"]==left["evaluation"]
            and all(r["policy"][k]==p[k] for k in ("manifest","recipe_sha256","native_sha256"))
            and all(r["start"][k]==start[k] for k in ("seed","recipe","prefix","initial_native_state_sha256",
                "initial_native_sha256","post_native_cpu_rng_sha256","native_adamw_signature_sha256"))
            for r in rows), "Mixed seed, initialization, optimizer, data or evaluator")
    require(j1["start"]["initial_projection_sha256"]==j2["start"]["initial_projection_sha256"]
            and j1["start"]["supcon_weight"]==j2["start"]["supcon_weight"], "Projection mismatch")


def trio(paths, pins):
    *roots, native, plan = paths
    rows = [collect(root,arm,pin) for root,arm,pin in zip(roots,ARMS,pins,strict=True)]
    compare(rows)
    start, p = rows[0]["start"], rows[2]["policy"]
    header = read_manifest(native,p["manifest"])
    cfg = header["configuration"]
    require(header["seed"]==start["seed"] and header["recipe"]==start["recipe"]
            and header["recipe_sha256"]==p["recipe_sha256"]
            and cfg["matching"]["seed"]==header["seed"] and cfg["runtime_config_sha256"]==data.RUNTIME_CONFIG_SHA256
            and (cfg["batch"],cfg["workers"],cfg["imgsz"],cfg["horizon"],cfg["mask_ratio"],
                 cfg["overlap_mask"],cfg["nbs"])==(32,2,640,200,4,True,32)
            and cfg["native_sha256"]==data.NATIVE_IDENTITY_SHA256 and cfg["catalogue_sha256"]==data.MANIFEST_SHA256
            and cfg["train_list_sha256"]==data.TRAIN_LIST_SHA256
            and cfg["augmentation"]=={**data.AUGMENTATION,"scale":.2 if header["recipe"]=="S" else .5},
            "Mismatched native configuration")
    direct_targets = 0
    for epoch,entry in enumerate(header["epochs"]):
        plans = plan_rows(plan,p["plan_sha"],epoch,header,p["manifest"])
        for i,(row,selection) in enumerate(zip(read_member(native,header,entry),plans,strict=True)):
            u = 21*epoch+i
            expected = [row["native"]["augmented_tensors_sha256"],row["trace_sha256"]]
            require(all(r["clock"][u][:2]==expected for r in rows), f"Input drift at U{u+1}")
            b, cls = row["b04"], selection["classes"]
            picked = selection["selected"]
            chosen = set(picked)
            cells = [c for c in b["candidates"] if c[0] in chosen]
            require(selection["b04_sha256"]==row["b04_sha256"] and len(cls)==7 and cls[5]==0
                    and picked==[c[0] for c in cells] and len(picked)==sum(cls)==len(b["historical"])
                    and all(c[3]>0 and c[4]>0 and c[5]==0 for c in cells)
                    and selection["target_sha256"]==[c[-1] for c in cells]
                    and len({c[1] for c in cells})==b["slots"]
                    and rows[2]["clock"][u][2:4]==[cls[:5]+cls[6:],b["slots"]], f"PCSS plan drift at U{u+1}")
            # Per-ROI hashes do not determine the bytes of a changed multi-ROI concatenation.
            if len(cells)<=1 or picked==b["historical"]:
                target = b["target"] if picked==b["historical"] else cells[0][-1]
                require(rows[2]["clock"][u][4]==target, f"PCSS target drift at U{u+1}")
                direct_targets += 1
    schedule = read(plan/"SEALED.json")
    require(sha256(plan/"SEALED.json")==p["plan_sha"] and schedule["native_sha256"]==cfg["native_sha256"]
            and schedule["catalogue_sha256"]==cfg["catalogue_sha256"], "Changed strict plan or paired catalogue")
    comparable = {**cfg,"seed":None,"matching":{**cfg["matching"],"seed":None}}
    return dict(seed=start["seed"],recipe=start["recipe"],initialization="COCO" if not start["prefix"] else "B05",
                prefix_sha256=start["prefix"]["transfer_sha256"] if start["prefix"] else None,
                native_e0=start["initial_native_state_sha256"],manifest=p["manifest"],plan=p["plan_sha"],
                native_inputs=p["native_sha256"],clock_steps=4200,val_jobs_per_arm=160,
                directly_checked_target_batches=direct_targets,changed_multi_roi_batches=4200-direct_targets,
                protocol=rows[0]["configuration"],evaluation=rows[0]["evaluation"],
                native_protocol=digest(comparable),review=schedule["review_sha256"],
                selection_protocol=digest({k:schedule[k] for k in ("schema","quality_sha256","prior_screen_sha256","floor")}),
                arms=[r["report"] for r in rows])


def combined(trios):
    first = trios[0]
    require(len(trios) in (1,2) and len({t["seed"] for t in trios})==len(trios)
            and len({a["task"] for t in trios for a in t["arms"]})==len(trios)*3, "Reused seed or task")
    if len(trios)==2:
        other = trios[1]
        require(all(first[k]==other[k] for k in ("recipe","initialization","prefix_sha256","protocol",
                "evaluation","native_protocol","review","selection_protocol")) and first["native_inputs"]!=other["native_inputs"]
                and first["native_e0"]!=other["native_e0"] and
                [a["adamw_sha256"] for a in first["arms"]]==[a["adamw_sha256"] for a in other["arms"]],
                "Different baseline or reused seed")
    return dict(status="PASS_FORMAL_FAIRNESS",seeds=sorted(trios,key=lambda t:t["seed"]),
                val_files=val.VAL_FILES_SHA,evaluator=val.EVALUATOR_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trio",action="append",nargs=5,required=True,type=Path,metavar=("J0","J1","PCSS","NATIVE","PLAN"))
    parser.add_argument("--receipt-sha",action="append",nargs=3,metavar=("J0","J1","PCSS"))
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    pins = a.receipt_sha or [[None]*3 for _ in a.trio]
    require(1<=len(a.trio)==len(pins)<=2, "Supply one receipt group per trio, or omit all")
    groups = [[safe(p) for p in t] for t in a.trio]
    dest = a.out.absolute()
    require(not dest.exists() and all(not dest.is_relative_to(p) for group in groups for p in group), "New output root")
    report = combined([trio(paths,hashes) for paths,hashes in zip(groups,pins,strict=True)])
    report["receipt_hashes_resupplied"] = bool(a.receipt_sha)
    save_json(outdir(dest)/"FAIRNESS.json",report)
    print(report["status"], [t["seed"] for t in report["seeds"]])


if __name__=="__main__":
    main()
