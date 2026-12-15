"""F50 uses the P6 epoch loop with a local horizon, inherited moments and independent stage verification."""
import gc
import os
from time import monotonic
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_v04 import pilot_run as io
from tools.pcss_phase5 import runtime as rt
from tools.pcss_phase5.run import approved_val
from scripts.pcss_phase6b.engine.admission import GIB, MIB
from scripts.pcss_phase6b.engine.worker import (sample,snapshot,row_identity,preview,lines,
                                               journal,binding,validate_journals)
from scripts.pcss_phase7.stages.checks import verify_steps


def replay_start(owned, policy, adapter, sealed, args):
    from scripts.pcss_phase6b.engine.evaluation import verify_epoch
    start = io.json_read(owned/"START.json")
    require(start["bindings"]==sealed and io.json_read(owned/"POLICY.json")==policy
            and not (owned/"DONE.json").exists(), "Restore owner")
    steps, epochs = lines(owned/"steps.jsonl"),lines(owned/"epochs.jsonl")
    require([s["step"] for s in steps]==list(range(1,len(steps)+1)) and len(steps)<=1050
            and [s["epoch"] for s in epochs]==list(range(1,len(epochs)+1))
            and len(epochs)*21<=len(steps)<=(len(epochs)+1)*21, "Restore clock")
    closed = len(epochs)//5*5
    saved = epochs[closed-1]["checkpoint"] if closed else start["e0_checkpoint"]
    require(saved["sha256"]==args.resume_pin,"Resume must name latest committed five-epoch boundary")
    best = {}
    for summary in epochs[:closed]:
        epoch = summary["epoch"]
        if epoch%5==0:
            check = summary["checkpoint"]
            io.verify_file(owned,check)
            for ref in summary["val"].values():
                io.verify_file(owned,ref)
            verify_epoch(owned,epoch,deep=False)
            io.read_candidate_eval(owned,summary["val"],check,epoch,best)
    rt.restore(owned,adapter,sealed,saved)
    return closed,steps,epochs,best,saved


def execute(args, policy, owned, session, smoke_done, progress):
    start_clock = monotonic()
    os.chdir(io.set_scratch(session)/"tmp")
    import torch
    import torchvision
    from ultralytics.utils.tal import TaskAlignedAssigner
    from scripts.pcss_phase6b.engine.evaluation import Validation, verify_epoch
    from scripts.pcss_phase6b.engine.initialize import initialize
    from scripts.pcss_phase6b.engine.prefetch import ReplayPool
    from tools.pcss_phase5.eval import frozen_evaluator
    cfg,arm = policy["config"],args.arm
    trial, resuming = args.stage=="smoke",args.stage=="resume"
    stage = "smoke" if trial else "formal"
    sealed = binding(policy,stage)
    horizon = 5 if trial else 50
    val, val_identity = approved_val(cfg)
    require(frozen_evaluator(val)==val_identity, "Frozen evaluation")
    guard = io.PilotIO(owned,val)
    tal = TaskAlignedAssigner._forward

    def on_gpu(self,scores,*inputs):
        require(scores.is_cuda,"GPU TAL required")
        return tal(self,scores,*inputs)

    with guard.scope(), patch.object(TaskAlignedAssigner,"_forward",on_gpu):
        adapter, ident = initialize(arm,cfg)
        if resuming:
            closed,existing,history,best,saved = replay_start(owned,policy,adapter,sealed,args)
            start = io.json_read(owned/"START.json")
            require(all(start[k]==v for k,v in ident.items()),"Resume initialization")
            require(closed<50,"Training updates already complete")
        else:
            closed,existing,history,best = 0,[],[],{}
            (owned/"checkpoints").mkdir()
            saved = rt.checkpoint(owned,adapter,sealed,0,0)
            start = dict(arm=arm,stage=stage,started_at=io.now(),code_commit=args.commit,config_sha256=digest(cfg),
                         bindings=sealed,from_fresh_coco=not bool(cfg["prefix"]),**ident,e0_checkpoint=saved,
                         evaluator_sha256=digest(val_identity))
            if not trial:
                prior = io.json_read(owned.parents[1]/args.trial/arm/"START.json")
                require(all(prior[k]==v for k,v in ident.items()) and
                        saved["role_state_sha256"]==prior["e0_checkpoint"]["role_state_sha256"],"Fresh E0 differs")
            write_json_exclusive(owned/"START.json",start)
        reference = [] if trial else lines(owned.parents[1]/args.trial/arm/"steps.jsonl")
        require(trial or len(reference)==105, "Same-arm Smoke chain")
        validator = Validation(output=owned/"val",scratch=owned/"val_runtime",frozen=val,guard=guard,bindings=sealed)
        resources = sample("E000" if not resuming else "resume")
        print("ADMITTED",args.stage,args.task,arm,cfg["seed"],digest(policy),resources,flush=True)
        feed = ReplayPool(args.root,args.manifest,session/"in",arm,plan=args.plan,plan_sha=args.plan_sha,
                          workers=args.workers,last_epoch=horizon,ram_mib=6144,timeout=420)
        with (feed,journal(owned/"steps.jsonl",existing) as steps,journal(owned/"epochs.jsonl",history) as epochs):
            for epoch in range(closed+1,horizon+1):
                progress.update(phase="TRAIN",epoch=epoch)
                epoch_t = monotonic()
                metrics = dict(epoch=epoch,resources=sample(f"E{epoch:03}"))
                rt.enter_epoch(adapter,epoch)
                costs = []
                for i,(packet,selected) in enumerate(feed.epoch(epoch-1)):
                    step = 21*(epoch-1)+1+i
                    progress.update(phase="TRAIN",attempted_step=step,adamw_calls=0,proto_cv2=None)
                    row = rt.update(adapter,packet,arm,cfg,step,selected,progress=progress,smoke=trial)
                    require(row["selected_class_exposures"]==row["class_exposures"], "Exposure count mismatch")
                    if not trial and step<=105:
                        ref = reference[step-1]
                        comparable = lambda z: {k:v for k,v in row_identity(z).items()
                                                if k!="inactive_decoder_bitwise_unchanged"}
                        require(digest(comparable(row))==digest(comparable(ref)), "Smoke/formal prefix mismatch")
                    if step<=len(existing):
                        require(digest(row_identity(existing[step-1]))==digest(row_identity(row)), "Uncommitted suffix drift")
                    else:
                        io.append_row(steps,row)
                    costs.append(row["seconds"])
                    progress["last_committed_step"] = step
                    del row,packet
                require(i==20 and step==21*epoch, "Incomplete epoch")
                rt.close_epoch(adapter,epoch)
                metrics.update(step=step,train_seconds=sum(costs),input_and_train_seconds=monotonic()-epoch_t)
                if epoch%5==0:
                    feed.assert_idle()
                    progress["phase"]="CHECKPOINT"
                    metrics["checkpoint_free"] = sample("checkpoint")["root_free"]
                    name = owned/"checkpoints"/f"E{epoch:03}.pt"
                    if resuming and name.exists():
                        saved = io.json_read(name.with_suffix(".receipt.json"))
                        payload = rt.read_checkpoint(owned,sealed,saved)
                        check = snapshot(adapter,epoch)
                        from tools.exp18.checkpoint import state_hash
                        require(all(check[k]==state_hash(payload["state" if k=="master" else k])
                                    for k in ("master","optimizer","ema","scheduler","scaler","rng"))
                                and check["criterion"]==payload["criterion"] and check["backend"]==payload["backend"],
                                "Interrupted boundary could not be reproduced")
                        del payload
                    else:
                        saved = rt.checkpoint(owned,adapter,sealed,epoch,step)
                    metrics["checkpoint"] = saved
                    if not trial and epoch==5:
                        require(saved["role_state_sha256"]==smoke_done["endpoint"]["checkpoint"]["role_state_sha256"],
                                "Formal E005 did not reproduce Smoke role identities")
                        require(saved["bytes"]<=smoke_done["endpoint"]["checkpoint"]["bytes"]+2*MIB,"E005 allocation")
                    progress["phase"]="VAL"
                    val_t = monotonic()
                    jobs = validator.run_epoch(adapter,epoch=epoch,checkpoint_path=io.verify_file(owned,saved),
                                               role_state_sha256=saved["role_state_sha256"])
                    require(set(jobs)==set(io.VAL_JOBS),"Missing boundary receipt")
                    io.read_candidate_eval(owned,jobs,saved,epoch,best)
                    pred = validator.prediction_usage[epoch]
                    metrics.update(val=jobs, val_seconds=monotonic()-val_t,predictions=pred)
                    if trial or epoch==50:
                        proof = verify_epoch(owned,epoch)
                        require(proof["status"]=="PASS","Prediction readback")
                    remain = horizon//5-epoch//5
                    metrics["projected_remaining_bytes"] = remain*(saved["bytes"]+2*MIB+int(pred["bytes"]*1.35))
                    metrics["boundary_free"] = sample("post-val")["root_free"]
                metrics["seconds"] = monotonic()-epoch_t
                if epoch>len(history):
                    io.append_row(epochs,metrics)
                elif epoch%5:
                    require(history[epoch-1]["step"]==step,"Recovered suffix epoch")
                print("CREDIT",args.task,stage,arm,epoch,step,round(metrics["seconds"],2),
                      round(sum(costs),2),metrics.get("boundary_free"),flush=True)
                if epoch%5==0:
                    require(metrics["boundary_free"]>8*GIB+metrics["projected_remaining_bytes"], "Forecast reserve")
            feed.assert_idle()
            effective_heads = adapter.ema.head_active_updates
            resume_hash = None
            if trial:
                progress["phase"]="U106"
                before = snapshot(adapter,5)
                baseline = preview(adapter,feed,arm,cfg,progress)
                del adapter
                gc.collect()
                torch.cuda.empty_cache()
                adapter, fresh = initialize(arm,cfg)
                require(fresh==ident,"Fresh restore E0")
                restored = rt.restore(owned,adapter,sealed,saved)
                require(snapshot(adapter,5)==before, "Continuous vs restored E005 state differs")
                recovered = preview(adapter,feed,arm,cfg,progress)
                require(baseline==recovered,"U106 differs after restore")
                resume_hash = write_json_exclusive(owned/"RESUME.json",dict(status="PASS",restored=restored,
                                continuous=baseline,reloaded=recovered,e005=before,TEST=0))["sha256"]
        progress["phase"]="CLOSURE"
        verify_steps(args.task,lines(owned/"steps.jsonl"),cfg["seed"],ident["p7_stage_identity"]["calibration"])
        stats = validate_journals(owned,policy,horizon,effective_heads)
        require(guard.cpu.events["blocked_TEST"]==guard.train.events["blocked_TEST"]==0
                and set(best)=={"MASTER","EMA"} and step==horizon*21,"Invalid closure")
        stats["seconds_this_session"] = monotonic()-start_clock
        write_json_exclusive(session/"FINISHED.json",dict(seconds=stats["seconds_this_session"],
                             pool=sha256(session/"in/POOL.json"),end=sample("close")))
        stats["seconds"] = sum(r["seconds"] for r in lines(owned/"epochs.jsonl")) if resuming else stats["seconds_this_session"]
        end = dict(checkpoint=saved,val=jobs,best=best)
        doc = dict(status="TRAIN_COMPLETE",arm=arm,stage=stage,seed=cfg["seed"],started_at=start["started_at"],
                   finished_at=io.now(),effective_updates=step,val_passes=horizon//5*4,TEST=0,amp_skips=0,
                   policy_sha256=digest(policy),start_sha256=sha256(owned/"START.json"),endpoint=end,
                   resume_sha256=resume_hash,e2e_endpoints={},**stats)
        pin = write_json_exclusive(owned/"DONE.json",doc)["sha256"]
        fsync_directory(owned)
        print("COMPLETE",stage,arm,step,pin,flush=True)
