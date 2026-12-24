"""Single-claim runtime. TRAIN-only Smoke runs through E005 and the next update."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import json
import time
import os
import sys
import torch
from .policy import (PLAN,ROOT,TMP,SOURCE,OUT,PIN,TRACK,NUMERIC,HEADS,require,point,read,seal,
                     sha256,digest,latest,safe_id,sync)
from .state import (build,clocks,enter,snapshot,save,load,restore,numeric,check_grad,profile,group)
from .packets import Packets,manifest
from .methods import forward,total
from .gradients import describe,vjps,parameters
from .numeric_gate import reference,certify


def domain_norms(torch,model,legacy_fn):
    result=legacy_fn(torch,model)
    if hasattr(model,'region_projection') and any(p.grad is not None for p in model.region_projection.parameters()):
        for key,prefix in [('native','model.'),('projection','region_projection.')]:
            values=[p.grad.detach() for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
            result[key]=float(torch.stack(torch._foreach_norm(values,2.)).norm())
            require(0<=result[key]<float('inf'),'domain norm')
    return result


def update(a,packet,weights,charge,*,observe=False,disabled=False,verify=False):
    from tools.pcss_phase2.runtime import tracked_bn, gradient_norms
    from tools.pcss_phase2.dynamic import dynamic_vjp_context
    from tools.exp18.checkpoint import state_hash,_tree
    step=packet['identity']['step']
    p=point(step,legacy=a.identity['legacy'])
    require(all(p[k]==packet['identity'][k] for k in TRACK[:4]),'step identity')
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    for g,lr,wd in zip(a.optimizer.param_groups,p['lr'],p['weight_decay'],strict=True):
        require(list(g['betas'])==p['betas'] and g['eps']==1e-8 and wd==g['weight_decay'],'group clock')
        g['lr']=lr
    scale=a.scaler.state_dict()
    a.optimizer.zero_grad(set_to_none=True)
    before=tracked_bn(a.model)
    def head_sig(i):
        return state_hash(_tree([{k:v for k,v in m.state_dict().items() if group(k)==i}
                                 for m in (a.model,a.ema.ema)]+[
            {k:a.optimizer.state.get(z) for k,z in a.model.named_parameters() if group(k)==i}],native=True))
    check=[head_sig(i) for i in range(2)] if verify else None
    audit=None
    with a.precision as precision:
        precision.begin_step(step)
        with dynamic_vjp_context() if observe else nullcontext():
            with torch.autocast('cuda',dtype=torch.float16):
                losses,active,info=forward(a,packet,disabled=disabled)
                value=total(losses,weights)
            require(bool(value.isfinite()),'nonfinite loss')
            precision.forward_receipt(expect_normal=info['n_forward'])
            if observe:
                components=vjps(a,losses,precision)
                audit=dict(vjps=len(components),ratios=describe(components,weights))
                coeff,other=reference(a,active,losses,value,weights,components,scale['scale'],precision)
            a.scaler.scale(value).backward()
            precision.backward_receipt(scale=scale['scale'])
            a.scaler.unscale_(a.optimizer)
            check_grad(a.model,active)
            if observe:
                actual={n:q.grad.detach() for n,q in parameters(a.model).items() if q.grad is not None}
                audit.update(certify(actual,components,coeff,other))
                del components,other,actual
            if observe:
                before_move={n:p.detach().clone() for n,p in parameters(a.model).items()}
            pre=domain_norms(torch,a.model,gradient_norms)
            norm=float(torch.nn.utils.clip_grad_norm_(a.model.parameters(),10.,error_if_nonfinite=True))
            post=domain_norms(torch,a.model,gradient_norms)
        effects=[]
        hook=a.optimizer.register_step_post_hook(lambda *_:effects.append(1))
        charge(step,observe)
        try:
            a.scaler.step(a.optimizer)
            a.scaler.update()
        finally:
            hook.remove()
        require(effects==[1],'AMP skip or repeat')
        if observe:
            from .gradients import norms
            audit['movement']=norms({n:p.detach()-before_move[n] for n,p in parameters(a.model).items()})
            del before_move
        expected=dict(scale)
        expected['_growth_tracker']+=1
        if expected['_growth_tracker']==expected['growth_interval']:
            expected['_growth_tracker']=0
            expected['scale']*=expected['growth_factor']
        require(expected==a.scaler.state_dict(),'AMP clock')
        a.optimizer.zero_grad(set_to_none=True)
        a.ema.update(a.model,active)
        clocks(a,step)
        require(bool((tracked_bn(a.model)-before).eq(1).all()),'BN should advance only on A')
        if verify:
            for i,on in enumerate(active):
                if not on:
                    require(head_sig(i)==check[i],'inactive drift')
    torch.cuda.synchronize()
    return dict(**packet['identity'],**info,lr=p['lr'],loss=float(value.detach()),yolo_loss=float(losses['Y'].detach()),
                components={k:float(v.detach()) for k,v in losses.items()},amp_scale=scale['scale'],amp_skips=0,
                adamw_calls=1,ema_updates=step,head_updates=a.ema.counts[:],active=list(active),preclip=pre,
                postclip=post,clip=min(1.,10./(norm+1e-6)),proto_cv2=precision.evidence,observation=audit,
                seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def compare(r,ref,keys):
    drift=[k for k in keys if r[k]!=ref[k]]
    require(not drift,f"U{r['step']} numerical drift {drift}")


def row_common(row):
    return {k:v for k,v in row.items() if k not in ('seconds','peak_allocated','peak_reserved','observation')}


def write_row(stream,row):
    stream.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stream.flush()
    os.fsync(stream.fileno())


def native_role(x):
    from tools.exp18.checkpoint import state_hash
    return [state_hash({k:v for k,v in m.items() if group(k)==2}) for m in (x['state'],x['ema']['state'])]


class Meter:
    def __init__(self,out,claim):
        self.stop=out.parent/'STOP.json'
        self.claim=claim
        self.file=(out/'charges.jsonl').open('x',encoding='ascii')
        self.counts={k:0 for k in claim['reserve']}
        self.stage=claim['stage']
        self.formal=self.stage=='formal'
        self.deadline=claim['deadline']
        self.last=claim.get('resume_epoch',claim['start'])*21

    def charge(self,key,tag):
        require(not self.stop.exists(),'resource fence')
        require(time.time()+90<self.deadline,'time reserve before physical call')
        require(self.counts[key]<self.claim['reserve'][key],'exhausted '+key)
        self.counts[key]+=1
        write_row(self.file,dict(kind=key,tag=tag,at=time.time()))

    def step(self,u,observe):
        require(u==self.last+1,'non-sequential optimizer')
        self.last=u
        repair=u<=self.claim.get('replay_until',0)
        if observe and self.formal:
            require(not repair or u in self.claim.get('resample',[]),'observed restart path')
        self.charge(('replay' if repair else 'formal') if self.formal else 'engineering',u)

    def val(self,key,tag):
        self.charge('repair_val' if tag in self.claim.get('repeat_val',[]) else key,tag)


def pass_epoch(a,out,c,guard,val,binding,epoch,saved,meter):
    from .evaluate import evaluate
    return {f'{role}_{mode}':evaluate(a,out,binding,guard,val,epoch,role,mode,saved,meter.val)
            for role in PLAN['val']['roles'] for mode in PLAN['val']['modes']}


def train(out,c,guard,val,meter):
    from tools.exp18.checkpoint import state_hash
    from .evaluate import evaluate
    seed,arm,stage=c['seed'],c['arm'],c['stage']
    legacy=stage=='legacy'
    disabled=stage=='disabled'
    cold=stage=='cold'
    formal=stage=='formal'
    weights=c['weights']
    ref=manifest(seed,full=True)
    binding=dict(seed=seed,arm_id=arm,method=c['task'],run=c['id'],approval_sha256=PIN,
                 source=c['commit'],weights=weights,calibration=c.get('decision'))
    a=build(arm,seed,legacy=legacy)
    if not legacy:
        require(a.identity==c['init'],'GPU vs CPU identity')
    seal(out/'START.json',dict(binding=binding,identity=a.identity))
    if stage=='history':
        hist=ref['val'][str(c['end'])]
        p=ROOT/f"history/{seed}/E{c['end']:03}.pt"
        require(sha256(p)==hist['binding']['checkpoint_sha256']==ref['states'][p.name],'history VAL ID')
        x=torch.load(p,map_location='cpu',weights_only=True)
        a.model.load_state_dict(x['state'],strict=True)
        evaluate(a,out,binding,guard,val,c['end'],'MASTER','STANDARD',{'sha':sha256(p)},meter.val,historical=hist)
        return
    old=read(OUT/'NUMERIC.json')['history'][str(seed)]
    expected=None
    if c.get('compare'):
        h=ROOT/'jobs'/safe_id(c['compare'])/'run'
        expected=read(h/'WITNESS.json')
        require(read(h/'DONE.json')['witness']==sha256(h/'WITNESS.json'),'witness unbound')
    first=c.get('resume_epoch',c['start'])
    if first:
        origin=c['repair'] if first>c['start'] else c['previous']
        prev=ROOT/'jobs'/safe_id(origin)/'run'
        x=load(prev/f"checkpoints/E{first:03}.pt")
        require(x['bindings']['weights']==weights and x['bindings']['calibration']==c.get('decision')
                and x['bindings']['method']==c['task'],'restore recipe')
        restore(a,x)
        del x
    else:
        e0=save(a,out,0,binding)
        z=snapshot(a)
        require(native_role(z)==[old['0']['state']]*2 and
                all(numeric(z)[k]==old['0'][k] for k in ('backend','rng','scaler')),'initial native and RNG')
        if legacy:
            require(numeric(z,old=True)==old['0'],'old E000 full state')
        del z
    packets=Packets(out,c['id'],seed,arm)
    witness={}
    if stage in ('smoke','disabled') or formal and c['start']==0:
        witness['rows']=[]
    with (out/'steps.jsonl').open('x') as log:
        from .recovery import prefix
        suffix=prefix(c,out,log)
        for epoch in range(first+1,c['end']+1):
            require(not meter.stop.exists() and time.time()+180<meter.deadline,'epoch or resource margin')
            started=time.monotonic()
            enter(a,epoch)
            packets.open(epoch-1)
            count=1 if epoch==6 and stage in ('cold','smoke') else 21
            for i in range(count):
                u=(epoch-1)*21+i+1
                raw=packets.take()
                observe=arm!='J0' and stage in ('smoke','formal') and u in PLAN['observations'] and u not in c.get('seen',[])
                if u==1 and not legacy:
                    untouched={k:p.detach().clone() for k,p in a.model.named_parameters()}
                if observe and formal:
                    meter.charge('diagnostics',u)
                row=update(a,raw,weights,meter.step,observe=observe,disabled=disabled,verify=not formal)
                if u in suffix:
                    prior=suffix[u]
                    compare(row,prior,row_common(row).keys())
                    if u in c['seen']:
                        require(not observe and prior['observation'] is not None,'duplicate VJP')
                        row['observation']=prior['observation']
                write_row(log,row)
                if legacy:
                    compare(row,ref['numerical'][u-1],NUMERIC)
                if u==1 and not legacy:
                    compare(row,ref['numerical'][0],('yolo_loss','native_loss_parts',*TRACK))
                    require(row['lr']==[0.]*3 and all(torch.equal(untouched[k],p)
                            for k,p in a.model.named_parameters()),'U1 parameter identity')
                    del untouched
                if u<=106 and 'rows' in witness:
                    witness['rows'].append(row_common(row))
                if disabled:
                    compare(row,expected['rows'][u-1],NUMERIC)
                if (formal or cold) and u<=106:
                    compare(row,expected['rows'][u-1],row_common(row).keys())
                if u in (105,106) and stage in ('legacy','disabled','smoke','formal','cold'):
                    x=snapshot(a)
                    witness[str(u)]=numeric(x)
                    witness[f'native{u}']=native_role(x)
                    if legacy:
                        compare(dict(step=u,**numeric(x,old=True)),old['5'],old['5'].keys())
                    if disabled:
                        require(expected['native105']==native_role(x),'disabled U105 role')
                    if formal or cold:
                        compare(dict(step=u,**numeric(x)),expected[str(u)],expected[str(u)].keys())
                    del x
                del raw
            record=dict(epoch=epoch,steps=count,last=meter.last)
            if count==21 and epoch%5==0:
                saved=save(a,out,epoch,binding)
                record['checkpoint']=saved
                if formal:
                    record['jobs']=pass_epoch(a,out,c,guard,val,binding,epoch,saved,meter)
            record['seconds']=time.monotonic()-started
            record['packet_seconds']=packets.seconds
            marker=out/f'epoch_{epoch:03}.json'
            seal(marker,record)
            packets.close(marker)
            print(c['id'],epoch,meter.last,round(record['seconds'],2),flush=True)
    seal(out/'WITNESS.json',witness)


def run(job):
    from tools.pcss_v04 import pilot_run
    from tools.pcss_phase2.run import approved_val
    from ultralytics.utils.tal import TaskAlignedAssigner
    c=read(job/'CLAIM.json')
    require(job==ROOT/'jobs'/safe_id(c['id']) and c['protocol']==PIN,'job scope')
    out=job/'run'
    out.mkdir()
    scratch=pilot_run.set_scratch(out)
    os.chdir(scratch/'tmp')
    os.environ['PYTHONPATH']=str(SOURCE)
    val,_=approved_val(profile(c['seed']))
    guard=pilot_run.PilotIO(out,val)
    lease=TMP/c['id']
    lease.mkdir(exist_ok=False)
    require(lease.resolve(strict=True)==lease and lease.stat().st_dev==TMP.parent.stat().st_dev,'shm mount')
    guard.cpu.output_roots+=(lease,)
    original=TaskAlignedAssigner._forward
    def cuda_only(assigner,scores,*args):
        require(scores.is_cuda,'TAL CPU fallback')
        return original(assigner,scores,*args)
    meter=Meter(out,c)
    with guard.scope(),patch.object(TaskAlignedAssigner,'_forward',cuda_only):
        train(out,c,guard,val,meter)
    meter.file.close()
    require(guard.cpu.events['blocked_TEST']==guard.train.events['blocked_TEST']==0,'TEST fence')
    require(meter.counts==c['reserve'],'incomplete call accounting')
    seal(out/'DONE.json',dict(id=c['id'],protocol=PIN,claim=sha256(job/'CLAIM.json'),
                              counts=meter.counts,at=time.time(),charges=sha256(out/'charges.jsonl'),
                              witness=sha256(out/'WITNESS.json') if (out/'WITNESS.json').exists() else None))


if __name__=='__main__':
    run(Path(sys.argv[1]))
