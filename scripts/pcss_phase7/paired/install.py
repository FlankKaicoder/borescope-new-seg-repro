"""D01/D03 hooks for the original H200 owner, recovery, AMP, Clip10, EMA and VAL loop."""
from functools import partial
import json
import math
from unittest.mock import patch

from tools.exp18.common import digest,require
from scripts.pcss_phase7.a03.consume import Qualification
from scripts.pcss_phase7.a03.identity import PIN
from scripts.pcss_phase7.stages.inputs import PREFIX,REPLAY
from scripts.pcss_phase7.stages.state import check_path
from . import calibrate,semantic,receipts
from .pool import coefficient,Pool


def policy(cfg):
    stage=cfg["p7_stage"]
    task=cfg["p7_task"]
    require(cfg["seed"]==cfg["decoder_seed"]==42 and cfg["recipe"]=="A0" and cfg["prefix"]==PREFIX
            and cfg["test_authorized"] is False and cfg["supcon"]==8 and cfg["arms"]["pcss"]["proto_weight"]==24
            and cfg["clip_global_norm"]==10 and cfg["schedule_epochs"]==200,"Paired factory")
    doc=json.loads(check_path(stage["gate"],stage["sha256"]).read_bytes())
    require(task in ("D01","D03"),"Unexpected task")
    if task=="D01":
        require(set(stage)=={"gate","sha256","qual"} and doc["schema"]=="P7_A02_GATE_V1"
                and doc["kind"]=="history" and doc["status"]=="D01_WINDOW" and doc["observations"]==94
                and doc["formal_updates"]==0 and doc["window"] in ([1,80],[41,120])
                and len(doc["evidence"])==2 and all(x["enough"] for x in doc["evidence"])
                and (all(x["mid_qualified"] for x in doc["evidence"]) if doc["window"]==[41,120]
                     else not any(x["early_harm"] for x in doc["evidence"])), "D01 timing decision")
        qual=Qualification(stage["qual"],42)
        details=dict(arm="pcss",window=doc["window"],coefficient=24.,level="Q0")
    else:
        require(set(stage)=={"gate","sha256","qual","support","support_sha"}
                and stage["support_sha"]==calibrate.SUPPORT_SHA,"D03 support receipt")
        scale=receipts.d03(doc)
        qual=Qualification(stage["qual"],42,support=stage["support"],support_sha=stage["support_sha"])
        details=dict(arm="j0",window=None,coefficient=scale,level="Q2",
                     start=doc["start"],support=stage["support_sha"])
    return dict(task=task,gate=stage["sha256"],qualification=PIN,plan=REPLAY[42][1],**details),qual


def census(assignment,qual,n):
    d01=assignment["task"]=="D01"
    counts=[0]*6
    rois=weighted=slots=active=cells=single=0
    peak_n=peak_roi=0
    for step in range(1,n+1):
        if d01:
            wt=coefficient(assignment["window"],(step-1)//21+1)
            if not wt:
                continue
        else:
            wt=assignment["coefficient"]*min(1.,step/105)
        subset=qual.selection(step,assignment["level"])
        if not subset["keys"]:
            continue
        for i,q in enumerate(subset["classes"]):
            counts[i]+=q
        k=len(subset["keys"])
        m=len({qual.rows[key]["source"] for key in subset["keys"]})
        peak_roi=max(peak_roi,k)
        peak_n=max(peak_n,m)
        rois+=k
        weighted+=wt*k
        slots+=m
        active+=1
        cells+=sum(v["changed"] for v in subset["local"])
        single+=sum(v["changed"]==1 for v in subset["local"])
    return dict(steps=n,active=active,classes=counts,rois=rois,n=slots,peak_n=peak_n,peak_roi=peak_roi,
                cells=cells,single=single,coefficient_times_roi=weighted)


def dormant(packet):
    import torch
    require(packet["auxiliary"] is None and packet["regions"] is not None
            and not any(packet["selected_class_exposures"]),"D01 outside window requires pure J1")
    return dict(packet,auxiliary=dict(target=torch.empty(0,16,16,dtype=torch.long),
                foreground_class=torch.empty(0,dtype=torch.long),normal_images=None),
                evidence=dict(packet["evidence"],selected_pair_count=0))


def d01_update(original,adapter,packet,config,step,selected,qual,assignment,**kwargs):
    from tools.pcss_phase5 import runtime as rt
    arm="pcss"
    window=assignment["window"]
    wt=coefficient(window,(step-1)//21+1)
    if wt:
        _,meta=qual.bind(packet,"Q0")
        require(meta["classes"]==selected,"D01 class population")
    else:
        packet=dormant(packet)
        require(not any(selected),"Sleeping decoder received pairs")
        meta=None
    cfg=dict(config,arms=dict(config["arms"],pcss=dict(config["arms"][arm],proto_weight=wt)))
    model=adapter.model
    require(model._phase5_proto_weight==24 and model._phase5_supcon==8,"D01 policy changed")
    model._phase5_proto_weight=wt
    try:
        # The P5 inactive fingerprint covers MASTER, EMA and every decoder optimizer slot.
        kwargs["smoke"]=True
        row=original(adapter,packet,arm,cfg,step,selected,**kwargs)
        require(row["loss_weights"]==dict(yolo=1.,supcon=8,pcss=wt)
                and row["active_rois"]==sum(selected) and row["normal_images"]==(meta["n_count"] if meta else 0)
                and (row["n_bn_unchanged"] is True if any(selected) else
                     row["inactive_decoder_bitwise_unchanged"] is True),"D01 activity contract")
        row["pair_identity"]=meta["sha256"] if meta else None
        return row
    finally:
        model._phase5_proto_weight=24.


def d03_update(original,adapter,packet,config,step,selected,qual,assignment,**kwargs):
    from tools.pcss_phase5 import runtime as rt
    require(not any(selected),"D03 acquired a decoder clock")
    pair=qual.bind(packet,"Q2")
    wt=assignment["coefficient"]*min(1.,step/105)
    evidence=[]
    base=rt._forward
    def full(*args):
        result,_,local=semantic.forward(base,*args,pair=pair,weight=wt)
        evidence.append(local)
        return result
    with patch.object(rt,"_forward",full):
        row=original(adapter,calibrate.native_packet(packet),"j0",config,step,selected,**kwargs)
    local,=evidence
    local['raw']=receipts.raw(packet)
    require(row["decoder_updates"]==row["active_rois"]==0 and row["supcon_loss"] is None
            and row["loss_weights"]==dict(yolo=1.,supcon=0.,pcss=0.,local=wt)
            and math.isclose(row["loss"],row["yolo_loss"]+wt*(local["loss"] or 0.),rel_tol=2e-6,abs_tol=1e-6),
            "D03 loss identity")
    row["local"]=local
    return row


def validate(rows,assignment,qual):
    count=len(rows)
    receipts.journal(rows,assignment)
    budget=census(assignment,qual,count)
    d01=assignment["task"]=="D01"
    observed=[0]*6
    n=k=active=cells=single=0
    weighted=0.
    for i,row in enumerate(rows,1):
        require(row['epoch']==(i-1)//21+1 and row['step']==i,'A0 chronological order')
        if d01:
            wt=coefficient(assignment["window"],row["epoch"])
            require(row["loss_weights"]["pcss"]==wt and row["loss_weights"]["supcon"]==8,
                    "D01 decay changed")
            if wt:
                selection=qual.selection(i,"Q0")
                require(row["class_exposures"]==selection["classes"] and row["pair_identity"],"D01 subset")
            else:
                require(not row["pair_identity"] and not row["normal_images"] and not row["active_rois"]
                        and row["n_replay_sha256"] is None and row["inactive_decoder_bitwise_unchanged"] is True,
                        "Dormancy mismatch")
            classes,m=row["class_exposures"],row["normal_images"]
        else:
            local=row["local"]
            wt=assignment["coefficient"]*min(1.,i/105)
            classes,m=local["classes"],local["n"]
            selection=qual.selection(i,"Q2")
            require(local["weight"]==wt and local["rois"]==sum(classes) and selection["classes"]==classes
                    and local["cells"]==sum(r["changed"] for r in selection["local"])
                    and bool(m)==bool(local["cells"]) and bool(m)==bool(local["n_bn_unchanged"])
                    and not row["normal_images"] and row["decoder_updates"]==0, "D03 local support changed")
            cells+=local["cells"]
            single+=local["single"]
        active+=int(bool(sum(classes)))
        for j,x in enumerate(classes):
            observed[j]+=x
        n+=m
        k+=sum(classes)
        weighted+=wt*sum(classes)
        require(row["decoder_updates"]==(active if d01 else 0),"Decoder clock")
    require((observed,n,k,active,cells,single,weighted)==tuple(budget[key] for key in (
        "classes","n","rois","active","cells","single","coefficient_times_roi")),"Incorrect supervision totals")
    return budget


def install(cfg):
    from tools.pcss_phase5 import runtime as rt
    from scripts.pcss_phase6b.engine import worker,initialize,prefetch
    from scripts.pcss_phase7.stages import stream
    stream.install()
    require(rt.update.__module__=="tools.pcss_phase5.runtime","One paired task per process")
    assignment,qual=policy(cfg)
    d01=assignment["task"]=="D01"
    full=census(assignment,qual,4200)
    require(full["active"]>0 and (d01 or (full["n"],full["rois"],full["active"],full["cells"])==
            (13051,13657,3574,815900)), "Incomplete paired budget")
    # Original closure counts PCSS decoder updates. D03 has only local semantic updates.
    cfg.update(frozen_class_exposures=full["classes"] if d01 else [0]*6,
               frozen_active_aux_steps=full["active"] if d01 else 0,frozen_normal_slots=full["n"] if d01 else 0,
               p7_supervision=dict(**assignment,budget=full))
    factory,original,check=initialize.initialize,rt.update,worker.validate_journals
    config_sha=digest(cfg)

    def create(arm,config):
        require(arm==assignment["arm"] and digest(config)==config_sha,"Paired state")
        adapter,initial=factory(arm,config)
        require(initial['initial_native_state_sha256']==receipts.START,'Paired A0 E0 differs from T05')
        if not d01:
            require(initial["initial_native_state_sha256"]==assignment["start"],"D03 initial state differs")
        return adapter,dict(**initial,p7_paired=cfg["p7_supervision"])

    def update(adapter,packet,arm,config,step,selected,**kwargs):
        require(arm==assignment["arm"] and digest(config)==config_sha,"Paired update drift")
        fn=d01_update if d01 else d03_update
        return fn(original,adapter,packet,config,step,selected,qual,assignment,**kwargs)

    def closure(owned,policy,horizon,adapter_steps):
        stats=check(owned,policy,horizon,adapter_steps)
        rows=worker.lines(owned/"steps.jsonl")
        stats["effective_paired"]=validate(rows,assignment,qual)
        return stats

    initialize.initialize=create
    rt.update=update
    prefetch.ReplayPool=partial(Pool,policy=assignment,qual=qual)
    worker.validate_journals=closure
    return assignment,qual
