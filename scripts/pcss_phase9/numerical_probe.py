"""TRAIN-only A–F numerical forensics on isolated models, no optimizer step."""
from contextlib import ExitStack,nullcontext
import gc
import math
import json
import os
import time
import sys
from pathlib import Path
from unittest.mock import patch
import torch
from .policy import PIN,ROOT,TMP,SOURCE,TRACK,require,sha256,digest,seal,read,point,safe_id
from .state import build,restore,load,numeric,snapshot,enter,check_grad,profile,group
from .methods import forward,total
from .gradients import parameters,combine,norms,vjps
from .dual_vjp import component,compare,coefficients,independent,component_scale


def packet(source,arm,u):
    from tools.pcss_phase4 import replay_packets as p
    from tools.pcss_v04.train_packets import _train_index
    from .policy import REPLAY
    from .packets import manifest
    e,b=divmod(u-1,21)
    owner=ROOT/'jobs'/safe_id(source['id'])
    c=read(owner/'CLAIM.json')
    require(c['seed']==142 and c['stage']=='smoke' and sha256(owner/'CLOSE.json')==source['close']
            and sha256(owner/'CLAIM.json')==read(owner/'CLOSE.json')['claim'],'input owner')
    pair=source['role']=='c2'
    catalog=TMP/source['id']/source['role']/'epoch_cache'
    folder=catalog/safe_id(source['directory'])
    require(folder.resolve(strict=True)==folder and folder.parent==catalog and TMP.parent.is_mount(),'packet directory')
    meta=read(folder/'manifest.json')
    spec=read(folder/'spec.json')
    require(spec['epoch']==e==meta['epoch'] and digest(spec['bindings'])==meta['bindings']
            and spec['bindings']['pilot']['lease']==source['id'] and
            read(catalog/'_commits'/(folder.name+'.json'))['manifest_sha256']==digest(meta)
            and meta['packets'][b]['sha256']==source['packet'],'packet provenance')
    root,summary=p.read_marker(profile(142)['replay_root'],REPLAY)
    rows=p.load_epoch(root,summary,e)
    require(digest(rows)==spec['reference_sha256'],'reference identity')
    cursor=p.ReplayCursor(folder,meta,spec['bindings'],[digest(p.reference_identity(source['role'],r)) for r in rows])
    require(b==0,'first-batch incident set')
    raw=cursor.next_batch()
    pkt=p.prepare_packet(raw,index=_train_index())
    ev=pkt['evidence']
    identity=[u,e+1,b,len(pkt['native_batch']['img']),ev['native_batch_sha256'],ev['replay_trace_sha256']]
    require(identity==manifest(142)['inputs'][u-1] and raw['native']['augmented_tensors_sha256']==identity[4],
            'TRAIN native replay')
    pkt['identity']=dict(zip(TRACK,identity,strict=True))
    if arm in ('P0','A0','SP'):
        require(pair and ev['valid_pair_count']>0 and raw['matching_sha256']==ev['matching_sha256'],'PCSS packet')
        cnt=raw['frozen_exposure_by_class']
        pkt['selected']=[cnt[str(i)] for i in (0,1,2,3,4,6)]
    else:
        # Native S0/S1 U1 control uses the same native batch. Never run N or a decoder.
        pkt['auxiliary']=None
    return pkt


def log(out,kind,context):
    require(not (out.parent/'STOP.json').exists(),'diagnostic fence')
    with (out/'events.jsonl').open('a') as f:
        f.write(json.dumps(dict(at=time.time(),kind=kind,case=context))+'\n')
        f.flush()
        os.fsync(f.fileno())


def hypothetical(a,g):
    # Functional local arithmetic on copies. Never calls an optimizer or modifies a training tensor.
    params={n:p for n,p in a.model.named_parameters() if n in g}
    ordered=list(params)
    v={k:g[k].clone() for k in ordered}
    norm=torch.nn.utils.get_total_norm(list(v.values()),2.,error_if_nonfinite=True)
    clip=torch.clamp(10./(norm+1.e-6),max=1.)
    scaled={k:x*clip for k,x in v.items()}
    movement={}
    m1,m2={},{}
    for group_,names in zip(a.optimizer.param_groups,a.names,strict=True):
        b1,b2=group_['betas']
        lr=group_['lr']
        for k in names:
            if k not in scaled:
                continue
            p=params[k].detach()
            st=a.optimizer.state.get(params[k],{})
            step=int(st.get('step',0))+1
            z=scaled[k]
            m=st.get('exp_avg',torch.zeros_like(z)).lerp(z,1.-b1)
            w=st.get('exp_avg_sq',torch.zeros_like(z)).mul(b2).addcmul_(z,z,value=1.-b2)
            x=p*(1.-lr*group_['weight_decay'])
            x.addcdiv_(m,(w.sqrt()/math.sqrt(1.-b2**step)).add_(group_['eps']),value=-lr/(1.-b1**step))
            movement[k]=x-p
            m1[k]=m
            m2[k]=w
    return dict(norm=float(norm),clip=float(clip),post=norms(scaled),m1=norms(m1),m2=norms(m2),delta=norms(movement))


def reverse(job,case,route,weights):
    from tools.pcss_phase2.dynamic import _isolated_precision_hooks,dynamic_vjp_context
    from tools.pcss_phase2.runtime import tracked_bn
    from tools.exp18.checkpoint import state_hash,_tree
    arm,u=case['arm'],case['u']
    n=case['label']+'_'+route
    observed=route!='F'
    amp=route!='E'
    e=(u-1)//21
    src=ROOT/'jobs'/safe_id(case['state'])
    require(sha256(src/'CLOSE.json')==case['state_close'] and read(src/'CLAIM.json')['task']==arm+'_142','state owner')
    f=src/f'run/checkpoints/E{e:03}.pt'
    require(sha256(f.with_suffix('.json'))==case['side'],'state hash')
    a=build(arm,142)
    if e:
        x=load(f)
        require(x['bindings']['run']==src.name and x['bindings']['weights']==weights and x['step']==u-1,'checkpoint')
        restore(a,x)
        del x
    require(a.identity==read(src/'CLAIM.json')['init'] and numeric(snapshot(a))==read(f.with_suffix('.json'))['numeric'],
            'model state before diagnostic')
    enter(a,e+1)
    pkt=packet(case['source'],arm,u)
    for g,lr in zip(a.optimizer.param_groups,point(u)['lr'],strict=True):
        g['lr']=lr
    a.optimizer.zero_grad(set_to_none=True)
    before=tracked_bn(a.model)
    scale=a.scaler.state_dict()['scale'] if amp else 1.
    require(not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,'official TF32 flags')
    probes=[]
    torch.cuda.reset_peak_memory_stats()
    try:
        with ExitStack() as stack:
            if amp:
                precision=stack.enter_context(a.precision)
                precision.begin_step(u)
            else:
                precision=None
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cuda.matmul.allow_tf32=False
                def fp32_check(m,args,z):
                    require(args[0].dtype==z.dtype==torch.float32 and not torch.is_autocast_enabled('cuda')
                            and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32,
                            'FP32 reference')
                    probes.append(bool(z.requires_grad))
                stack.callback(a.model.model[-1].proto.cv2.register_forward_hook(fp32_check).remove)
            if observed:
                stack.enter_context(dynamic_vjp_context())
            if not amp and case.get('offload'):
                stack.enter_context(torch.autograd.graph.save_on_cpu())
            log(job,'forward',n)
            with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
                losses,active,info=forward(a,pkt)
                val=total(losses,weights)
            require(bool((tracked_bn(a.model)-before).eq(1).all()) and bool(val.isfinite()),'BN and loss')
            if amp:
                precision.forward_receipt(expect_normal=info['n_forward'])
            else:
                require(probes==([True,False] if info['n_forward'] else [True]),'FP32 branch coverage')
            mapping=coefficients(arm,active,losses,weights)
            params=parameters(a.model)
            v={}
            results=dict(input=digest(pkt['identity']),active=list(active),scale=scale,
                         tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32],
                         total=float(val.detach()),losses={k:float(x.detach()) for k,x in losses.items()})
            if observed:
                # B uses the identical observer as training, including isolated precision hooks.
                prior=numeric(snapshot(a))
                if amp:
                    for k in losses:
                        log(job,'B',n+'_'+k)
                    v=vjps(a,losses,precision)
                else:
                    for k,loss in losses.items():
                        log(job,'B',n+'_'+k)
                        gs=torch.autograd.grad(loss,tuple(params.values()),allow_unused=True,retain_graph=True)
                        v[k]=component(params,gs,1.)
                        del gs
                results['hashes']={k:state_hash(_tree(vec,native=True)) for k,vec in v.items()}
                if amp:
                    z={}
                    for k,loss in losses.items():
                        if k=='Y':
                            z[k]=v[k]
                            continue
                        log(job,'C',n+'_'+k)
                        with _isolated_precision_hooks(precision) as hooks:
                            gs=torch.autograd.grad((loss*mapping[k])*scale,tuple(params.values()),
                                                   allow_unused=True,retain_graph=True)
                            require(set(hooks)==(set() if k.startswith('S') else {'conv_fp32','recast'}),'weighted hooks')
                            z[k]=component(params,gs,scale)
                            del gs
                    c=combine(z,{k:1. for k in z})
                log(job,'D',n)
                d=independent(a,losses,mapping,scale,precision)
                require(numeric(snapshot(a))==prior and all(q.grad is None for q in a.model.parameters()),
                        'observation changed state')
            log(job,'backward',n)
            if amp:
                a.scaler.scale(val).backward()
                precision.backward_receipt(scale=scale)
                a.scaler.unscale_(a.optimizer)
            else:
                val.backward()
            check_grad(a.model,active)
            actual={k:p.grad.detach() for k,p in params.items() if p.grad is not None}
            results.update(norms=norms(actual),members=len(actual),after=numeric(snapshot(a)),
                           proto=precision.evidence if amp else probes)
            if observed:
                expected=combine(v,mapping)
                denom=component_scale(v,mapping)
                results['A_B']=compare(actual,expected,denom,layers=True)
                results['A_D']=compare(actual,d,denom,layers=True)
                if amp:
                    results['A_C']=compare(actual,c,denom,layers=True)
                    results['B_C']=compare(expected,c,denom,layers=True)
                    for k,vec in [('A',actual),('B',expected),('C',c)]:
                        log(job,'functional_adamw',n+'_'+k)
                        results[k+'_simulation']=hypothetical(a,vec)
                require(set(actual)==set().union(*(v[k].keys() for k in v)) and
                        set(v['Y'])=={k for k in params if group(k)==2} and len(v['Y'])==290,'topology')
                for part,vec in v.items():
                    if part=='Y':
                        continue
                    head=0 if part.startswith('S') else 1
                    require({k for k in vec if group(k)!=2}=={k for k in params if group(k)==head}
                            and any(k.startswith('model.16.') for k in vec)
                            and any(k.startswith('model.23.proto.cv2.') for k in vec)==bool(head),'component support')
            results['peak']=torch.cuda.max_memory_allocated()
            cpu={k:t.detach().cpu().clone() for k,t in actual.items()}
    finally:
        torch.backends.cudnn.allow_tf32=True
    return results,cpu


def execute(job):
    from tools.pcss_v04 import pilot_run
    from tools.exp18.guards import CPUExecutionGuard,TrainOnlyGuard
    from ultralytics.utils.tal import TaskAlignedAssigner
    require(job.parent==ROOT/'diagnostics' and job.resolve(strict=True)==job,'diagnostic namespace')
    req=read(job/'CLAIM.json')
    out=job/'run'
    out.mkdir()
    scratch=pilot_run.set_scratch(out)
    os.chdir(scratch/'tmp')
    class Fence(pilot_run.PilotIO):
        def __init__(self):
            self.root=out
            self.cpu=CPUExecutionGuard((out,),raw_roots=('/root/autodl-tmp/损伤训练数据集',))
            self.train=TrainOnlyGuard((out,),raw_roots=('/root/autodl-tmp/损伤训练数据集',))
            self.active=False
        def _read(self,value):
            self.train.check_read(value)
    guard=Fence()
    original=TaskAlignedAssigner._forward
    def cuda_only(assigner,scores,*args):
        require(scores.is_cuda,'TAL device')
        return original(assigner,scores,*args)
    def no_update(*a,**kw):
        raise AssertionError('diagnostics must not call AdamW.step')
    with guard.scope(),patch.object(TaskAlignedAssigner,'_forward',cuda_only),patch.object(torch.optim.AdamW,'step',no_update):
        for case in req['cases']:
            name=safe_id(case['label'])
            q=out/name
            q.mkdir()
            saved={}
            for route in ('A','F','E'):
                print('probe',name,route,flush=True)
                result,actual=reverse(out,case,route,req['weights'])
                if route=='A':
                    primary,vector=result,actual
                elif route=='F':
                    result['A_F']=compare(vector,actual,layers=True)
                    result['state_agreement']=all(primary[k]==result[k] for k in
                             ('input','total','losses','active','scale','proto','tf32','after'))
                else:
                    result['A_E_descriptive']=compare(vector,actual,layers=True)
                saved[route]=seal(q/(route+'.json'),result)
                del actual
                gc.collect()
                torch.cuda.empty_cache()
            del vector
            seal(q/'DONE.json',dict(case=case,records=saved))
            print('closed',name,flush=True)
    require(guard.cpu.events['blocked_TEST']==guard.train.events['blocked_TEST']==0,'TRAIN only')
    seal(out/'DONE.json',dict(protocol=PIN,claim=sha256(job/'CLAIM.json'),
                              events=sha256(out/'events.jsonl'),adamw=0,val=0))


if __name__=='__main__':
    execute(Path(sys.argv[1]))
