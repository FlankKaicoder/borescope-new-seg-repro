"""F50 only. Derived from the sealed Phase 6 worker, with absolute parent clock and local EMA."""
import gc
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
from tools.exp18.common import digest,require,sha256,write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_v04 import pilot_run as io
from tools.pcss_phase5 import runtime as rt
from tools.pcss_phase5.run import approved_val
from scripts.pcss_phase6b.engine.worker import (binding,replay_start,lines,sample,journal,
        row_identity,snapshot,preview,validate_journals)
from . import finetune as ft
from .initialization import old, PINS, sealed
from .fcheck import PAIRS
from .training import room
from .supervise import read, require_pass
from .policy import GIB,MIB,PIN,ARMS


def reference_rows(task):
    t=PAIRS[task]
    p=old(t)/'steps.jsonl'
    require(sha256(p)==PINS[t]['steps.jsonl'],'P7 trajectory')
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def execute(args, policy, owned, session, smoke_done, progress):
    start_clock = monotonic()
    from .finetune import initialize
    import torch
    import torchvision
    from ultralytics.utils.tal import TaskAlignedAssigner
    from scripts.pcss_phase6b.engine.evaluation import Validation, verify_epoch
    from .snapshots import hashes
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
            if read(owned/'START.json')['e0_checkpoint']['sha256']==args.resume_pin:
                saved=read(owned/'START.json')['e0_checkpoint']
                rt.restore(owned,adapter,sealed,saved)
                closed,existing,history,best=0,lines(owned/'steps.jsonl'),lines(owned/'epochs.jsonl'),{}
            else:
                closed,existing,history,best,saved = replay_start(owned,policy,adapter,sealed,args)
            start = io.json_read(owned/"START.json")
            require(all(start[k]==v for k,v in ident.items()),"Resume initialization")
            require(closed<50,"Training updates already complete")
        else:
            closed,existing,history,best = 0,[],[],{}
            (owned/"checkpoints").mkdir()
            saved = rt.checkpoint(owned,adapter,sealed,0,0)
            start = dict(arm=arm,stage=stage,started_at=io.now(),code_commit=args.commit,config_sha256=digest(cfg),
                         bindings=sealed,from_fresh_coco=False,p8_task=args.task,**ident,e0_checkpoint=saved,
                         evaluator_sha256=digest(val_identity))
            if not trial:
                prior = io.json_read(owned.parents[1]/args.trial/arm/"START.json")
                require(all(prior[k]==v for k,v in ident.items()) and
                        saved["role_state_sha256"]==prior["e0_checkpoint"]["role_state_sha256"],"Fresh E0 differs")
            write_json_exclusive(owned/"START.json",start)
        reference = [] if trial else lines(owned.parents[1]/args.trial/arm/"steps.jsonl")
        require(trial or len(reference)==105, "Same-arm Smoke chain")
        validator = Validation(output=owned/"val",scratch=owned/"val_runtime",frozen=val,guard=guard,bindings=sealed)
        margin=2**60
        highest=saved["bytes"]
        largest=0
        e005=smoke_done["e005_fields"] if smoke_done else None
        historical=reference_rows(args.task)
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
                    source=historical[step-1]
                    require(row['native_batch_sha256']==source['native_batch_sha256'] and
                            row['trace_sha256']==source['trace_sha256'] and row['lr']==source['lr'],
                            'A0 replay or LR mismatch')
                    if trial and step==1:
                        expected=read(require_pass(args.task,'l1')/'RESULT.json')['summary']['row']
                        require(digest(row_identity(row))==expected,'L1 identity')
                    free=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-row['peak_reserved_bytes']
                    margin=min(margin,free)
                    require(margin>=GIB,'VRAM')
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
                    left=1+(horizon-epoch)//5
                    room(args.task,left,left,highest,largest,large=True)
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
                    highest=max(highest,saved['bytes'])
                    if epoch==5:
                        e005=hashes(rt.read_checkpoint(owned,sealed,saved))
                        require(trial or e005==smoke_done['e005_fields'],'E005 all fields')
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
                    largest=max(largest,*[(owned/'predictions'/f'{epoch:03}_{r}.npz').stat().st_size
                                           for r in ('MASTER','EMA')])
                    room(args.task,left-1,left-1,highest,largest)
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
        stats = validate_journals(owned,policy,horizon,effective_heads)
        require(guard.cpu.events["blocked_TEST"]==guard.train.events["blocked_TEST"]==0
                and set(best)=={"MASTER","EMA"} and step==horizon*21,"Invalid closure")
        stats["seconds_this_session"] = monotonic()-start_clock
        write_json_exclusive(session/"FINISHED.json",dict(seconds=stats["seconds_this_session"],
                             pool=sha256(session/"in/POOL.json"),end=sample("close")))
        stats["seconds"] = sum(r["seconds"] for r in lines(owned/"epochs.jsonl")) if resuming else stats["seconds_this_session"]
        end = dict(checkpoint=saved,val=jobs,best=best)
        doc = dict(status="TRAIN_COMPLETE",arm=arm,stage=stage,task=args.task,seed=cfg["seed"],started_at=start["started_at"],
                   finished_at=io.now(),effective_updates=step,val_passes=horizon//5*4,TEST=0,amp_skips=0,
                   policy_sha256=digest(policy),start_sha256=sha256(owned/"START.json"),endpoint=end,
                   resume_sha256=resume_hash,e2e_endpoints={},e005_fields=e005,max_pt=highest,
                   max_npz=largest,margin=margin,**stats)
        pin = write_json_exclusive(owned/"DONE.json",doc)["sha256"]
        fsync_directory(owned)
        print("COMPLETE",stage,arm,step,pin,flush=True)
        return dict(done=pin,steps=step,eval=horizon//5*4,margin=margin,max_pt=highest,
                    max_npz=largest,peak=stats['peak_reserved_bytes'])


def parent_info(task):
    parent={'A03':'A01','A04':'A02'}[task]
    from .resume import owner
    d=require_pass(parent,'formal')
    owned=owner(parent)/'j0'
    done=read(owned/'DONE.json')
    require(sha256(owned/'DONE.json')==read(d/'RESULT.json')['summary']['done']
            and done['effective_updates']==4200 and done['task']==parent,'H200 source')
    best=done['endpoint']['best']['MASTER']
    receipt=best['checkpoint']
    p=owned/receipt['file']
    require(receipt['epoch']==best['epoch'] and sha256(p)==receipt['sha256']
            and p.parent==owned/'checkpoints','MASTER selected PT')
    return dict(seed=ARMS[task]['seed'],task=parent,epoch=best['epoch'],path=str(p),
                sha256=receipt['sha256'],master=receipt['role_state_sha256']['MASTER'])


def run_training(out,claim):
    import torch
    from scripts.pcss_phase6b.engine.prefetch import ReplayPool
    from scripts.pcss_phase6b.b02.isolation import train_io
    task,stage=claim['task'],claim['stage']
    ctl=sealed(PAIRS[task],'POLICY.json')
    cfg=ctl['config']
    for k in ('p7_stage','p7_task','r01'):
        cfg.pop(k,None)
    parent=parent_info(task)
    cfg.update(p8_task=task,p8_parent=parent,prefix=None,allow_one_optional_h200=False)
    ft.install(cfg,parent)
    policy=dict(task=task,config=cfg,arm='j0',schedule='F50',plan_sha=PIN,manifest=ctl['manifest'],
                code_commit=claim['code'],implementation=dict(source=claim['source'],parent=parent),
                native_sha256=ctl['native_sha256'],workers=ctl['workers'])
    if stage=='l1':
        guard=train_io(out)
        with guard.scope():
            a,_=ft.initialize('j0',cfg)
            rt.enter_epoch(a,1)
            with ReplayPool(Path(ctl['root']),ctl['manifest'],out/'in','j0',workers=1,
                            last_epoch=1,ram_mib=1536,timeout=420,probe=True) as feed:
                packet,selected=feed.first_batch(0)
                row=rt.update(a,packet,'j0',cfg,1,selected,progress={},smoke=True)
                margin=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-row['peak_reserved_bytes']
                require(margin>=GIB and row['native_batch_sha256']==reference_rows(task)[0]['native_batch_sha256']
                        and not any(guard.train.events.values()),'F50 L1')
                return dict(updates=1,eval=0,margin=margin,peak=row['peak_reserved_bytes'],
                            row=digest(row_identity(row)),post=snapshot(a,0))
    require(stage in ('smoke','formal','resume'),'F50 admission')
    trial=require_pass(task,'smoke') if stage!='smoke' else None
    smoke=read(trial/'j0/DONE.json') if trial else None
    if trial:
        require(smoke['policy_sha256']==digest(policy) and smoke['resume_sha256']==sha256(trial/'j0/RESUME.json'),
                'Smoke drift')
    args=SimpleNamespace(task=task,stage=stage,arm='j0',commit=claim['code'],workers=ctl['workers'],
                         manifest=ctl['manifest'],root=Path(ctl['root']),plan=None,plan_sha=None,
                         trial=trial.name if trial else '')
    if stage=='resume':
        from .resume import owner
        args.resume_pin=claim['dependencies']['resume']['pin']
        owned=owner(task)/'j0'
        session=owned/'run'/('recovery_'+out.name[-2:])
        require(read(owned/'POLICY.json')==policy,'resume identity')
    else:
        owned=out/'j0'
        write_json_exclusive(owned/'POLICY.json',policy)
        session=owned/'run/s01'
    return execute(args,policy,owned,session,smoke,{})
