"""One native A forward. Heads only receive valid objectives."""
from contextlib import ExitStack
import numpy as np
import torch
from .policy import CAL,MATRIX,require,digest


def relation(regions,mode):
    valid=regions.cells>0
    c=regions.classes[valid]
    g=regions.groups[valid]
    same=c[:,None]==c[None,:]
    cross=g[:,None]!=g[None,:]
    require(mode in ('ordinary','custom'),'contrast mode')
    candidates=cross if mode=='custom' else ~np.eye(len(c),dtype=bool)
    pos=candidates & same
    neg=candidates & ~same
    active=pos.any(1)
    if mode=='custom':
        active &= neg.any(1)
    counts=np.bincount(c[active],minlength=7)
    stats=dict(anchors=int(active.sum()),by_class=counts.tolist(),valid=len(c),
               total_by_class=np.bincount(c,minlength=7).tolist(),
               relations=int(candidates[active].sum()),positive=int(pos[active].sum()),
               negative=int(neg[active].sum()),within_source=int((candidates[active]&~cross[active]).sum()),
               positive_only=int((active&~neg.any(1)).sum()))
    return c,active,pos,candidates,stats


def contrast(z,mode,links):
    c,active,pos,candidates,stats=links
    if not stats['anchors']:
        return None
    with torch.autocast(z.device.type,enabled=False):
        logits=z.float()@z.float().T/CAL['temperature']
        p=torch.as_tensor(pos[active],device=z.device)
        mask=torch.as_tensor(candidates[active],device=z.device)
        logits=logits[torch.as_tensor(active,device=z.device)]
        loss=logits.masked_fill(~mask,-torch.inf).logsumexp(1)-logits.masked_fill(~p,0).sum(1)/p.sum(1)
        if mode=='ordinary':
            return loss.mean()
        weight=1/np.bincount(c[active],minlength=7)[c[active]]
        return (torch.as_tensor(weight/weight.sum(),dtype=torch.float32,device=z.device)*loss).sum()


def exposure(packet):
    from tools.pcss_phase2.runtime import branch_exposures
    p=packet['auxiliary']
    classes=[0]*6 if p is None else branch_exposures(p,packet['evidence'],packet['selected'])
    info=dict(roi=sum(classes),by_class=classes)
    if p is not None:
        ev=packet['evidence']
        require(info['roi']==ev['valid_pair_count'],'PCSS support')
        info.update(slots=len(p['normal_images']) if p['normal_images'] is not None else 0,
                    selected=packet['selected'],pair=digest({k:ev[k] for k in ('matching_sha256','target_bytes_sha256',
                        'normal_replay_sha256','boxes_a_bytes_sha256','boxes_n_bytes_sha256')}))
    return info


def forward(a,packet,*,calibrate=False,disabled=False):
    from tools.pcss_v04.integration_cuda import move
    from tools.pcss_v04.train_model import _SharedNativeRoute,_active_rows,_apply_decoder,weighted_instance_loss
    from tools.exp15.regions import project_regions
    model=a.model
    arm=a.identity['arm']
    mode,spatial=MATRIX['arms'][arm]
    require(not calibrate or arm=='SP','calibration graph')
    if disabled:
        mode,spatial=None,None
    modes=['ordinary','custom'] if calibrate else ([mode] if mode else [])
    links={m:relation(packet['regions'],m) for m in modes}
    region_active=any(v[4]['anchors']>0 for v in links.values())
    info=exposure(packet) if spatial else None
    decode=bool(info and info['roi'])
    normal=decode and spatial=='AN'
    route=_SharedNativeRoute(model) if normal else None
    batch=move(packet['native_batch'])
    require(batch['img'].shape==(packet['identity']['images'],3,640,640) and
            batch['img'].dtype==torch.uint8,'native packet shape')
    batch['img']=batch['img'].float().div_(255.)
    p3,proto=[],[]
    with ExitStack() as stack:
        if region_active:
            stack.callback(model.model[16].register_forward_hook(lambda _m,_a,x:p3.append(x)).remove)
        if decode:
            stack.callback(model.model[-1].proto.cv2.register_forward_hook(lambda _m,_a,x:proto.append(x)).remove)
        stats=route.capture(stack) if normal else None
        y,parts=model(batch)
    losses={'Y':y.sum()}
    if region_active:
        require(len(p3)==1 and p3[0].requires_grad and p3[0].shape[1:]==(64,80,80),'P3 topology')
        z=project_regions(p3[0],batch['masks'],packet['regions'],model.region_projection)
        for m,ln in links.items():
            if ln[4]['anchors']:
                losses['S0' if m=='ordinary' else 'S1']=contrast(z,m,ln)
    details={}
    if decode:
        require(len(proto)==1 and proto[0].requires_grad and proto[0].shape[1:]==(64,160,160),'Proto topology')
        aux=packet['auxiliary']
        if not normal:
            aux=dict(aux,normal_images=None)
        aux=move(aux)
        target,keep=_active_rows(aux,proto[0].device)
        labels=aux['foreground_class'][keep]
        require(int(keep.sum())==info['roi'] and labels.dtype==torch.long and bool(((labels>=1)&(labels<=6)).all())
                and tuple(a.weights.shape)==(7,) and float(a.weights[0])==0,'decoder classes')
        n=None
        if normal:
            images=aux['normal_images']
            if images.dtype==torch.uint8:
                images=images.float().div_(255.)
            require(images.is_floating_point() and len(images)==info['slots'],'N batch')
            n=route.run_normal(images,stats)
            require(not n.requires_grad and n.grad_fn is None,'N detached')
        for kind in (('A','AN') if calibrate else (spatial,)):
            paired=kind=='AN'
            logits=_apply_decoder(model.pcss_decoder,proto[0],aux['boxes_a'][keep].float(),(16,16),
                                  feature_n=n if paired else None,boxes_n=aux['boxes_n'][keep].float() if paired else None)
            values=weighted_instance_loss(logits,target[keep],labels,a.weights[labels])
            require(int(values['valid_instances'])==info['roi'],'decoder reduction count')
            losses[kind]=values['loss']
            details[kind]=[float(values[k].detach()) for k in ('ce','dice')]
    require(all(v.ndim==0 and bool(torch.isfinite(v)) for v in losses.values()),'finite component')
    return losses,(region_active,decode),dict(native_loss_parts={k:float(v.detach()) for k,v in parts.items()},
        contrast={m:x[-1] for m,x in links.items()},spatial=info,decoder=details,n_forward=normal)


def total(losses,weights):
    out=losses['Y']
    for k in ('S0','S1','A','AN'):
        if k in losses:
            w=weights[0 if k.startswith('S') else 1]
            require(np.isfinite(w) and w>0,'fixed lambda')
            out=out+w*losses[k]
    return out
