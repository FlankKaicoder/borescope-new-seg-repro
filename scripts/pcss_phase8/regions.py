"""Paired region contract on the exact native overlap raster."""
from dataclasses import dataclass
import numpy as np
from tools.exp18.common import require, digest


@dataclass
class Regions:
    positions: np.ndarray
    local: np.ndarray
    classes: np.ndarray
    positive: np.ndarray
    candidates: np.ndarray
    anchors: np.ndarray
    weights: np.ndarray
    record: dict


def relations(classes, groups):
    cl = np.asarray(classes,dtype=np.int64)
    gr = np.asarray(groups)
    require(cl.ndim==1 and cl.shape==gr.shape and np.isin(cl,range(7)).all(), 'relation inputs')
    across = gr[:,None]!=gr[None,:]
    pos = across & (cl[:,None]==cl[None,:])
    active = pos.any(1) & (across & ~pos).any(1)
    classes = cl[active]
    counts = np.bincount(classes,minlength=7)
    w = np.zeros(len(cl),np.float64)
    if active.any():
        w[active] = 1.0 / counts[classes] / (counts>0).sum()
    return pos,across,active,w


def inspect(batch, ids, trace):
    masks = np.asarray(batch['masks'])
    xywh = np.asarray(batch['bboxes'])
    slots = np.asarray(batch['batch_idx']).astype(int).reshape(-1)
    require(len(ids)==len(slots) and masks.shape==(len(batch['im_file']),160,160)
            and xywh.shape==(len(ids),4) and np.isfinite(xywh).all() and (xywh[:,2:]>0).all(),
            'invalid native geometry')
    local = np.empty(len(ids),np.int64)
    pixels = np.zeros(len(ids),np.int64)
    peak = 0
    for n,m in enumerate(masks):
        idx = np.flatnonzero(slots==n)
        peak = max(peak,len(idx))
        require(m.min()>=0 and m.max()<=len(idx),'unbound mask label')
        local[idx] = np.arange(1,len(idx)+1)
        pixels[idx] = np.bincount(m.astype(np.int64).reshape(-1),minlength=len(idx)+1)[1:]
    lo = np.clip(xywh[:,:2]-.5*xywh[:,2:],0,1)
    hi = np.clip(xywh[:,:2]+.5*xywh[:,2:],0,1)
    require((hi>lo).all(),'invalid clipped box')
    keep = np.flatnonzero(pixels>0)
    for i in keep:
        y,x = np.nonzero(masks[slots[i]]==local[i])
        require(x.min()>=lo[i,0]*160-2 and x.max()<=hi[i,0]*160+2 and
                y.min()>=lo[i,1]*160-2 and y.max()<=hi[i,1]*160+2,'raster/box disagreement')
    cl = np.array([ids[i].class_id for i in keep],dtype=np.int64)
    groups = [ids[i].visual_group_id for i in keep]
    pos,across,active,w = relations(cl,groups)
    original = [(ids[i].source_id,ids[i].polygon_ordinal) for i in keep]
    key = digest([trace,keep.tolist(),local.tolist(),pixels.tolist(),np.packbits(pos).tolist(),
                  np.packbits(across).tolist(),active.tolist(),w.tolist(),0.10])
    row = dict(trace=trace,identity=key,instances=len(ids),valid=len(keep),peak_image=peak,
               anchors=int(active.sum()),positives=int(pos.sum()),relations=int(across.sum()),
               repeats=len(keep)-len(set(original)),active_class=np.bincount(cl[active],minlength=7).tolist())
    return Regions(keep,local[keep],cl,pos,across,active,w,row)


def box_grid(boxes, side):
    import torch
    boxes = boxes.float()
    lo = (boxes[:,:2]-boxes[:,2:]*.5).clamp(0,1)*side
    hi = (boxes[:,:2]+boxes[:,2:]*.5).clamp(0,1)*side
    start = torch.arange(side,device=boxes.device,dtype=torch.float32)
    covered = (torch.minimum(hi[...,None],start+1)-torch.maximum(lo[...,None],start)).clamp_min(0)
    return covered[:,1,:,None]*covered[:,0,None,:]


def pool(feature, batch, r, mode, chunk=16):
    import torch
    import torch.nn.functional as F
    require(mode in ('box','polygon') and feature.shape[1:]==(64,80,80) and chunk>0,'P3 contract')
    dev = feature.device
    idx = torch.as_tensor(r.positions,device=dev)
    slots = batch['batch_idx'].reshape(-1)[idx].long()
    ids = torch.as_tensor(r.local,device=dev)
    output = []
    with torch.autocast(device_type=dev.type,enabled=False):
        for n in range(len(feature)):
            rows = (slots==n).nonzero().flatten()
            for off in range(0,len(rows),chunk):
                take = rows[off:off+chunk]
                if mode=='polygon':
                    grid = (batch['masks'][n]==ids[take,None,None]).float()
                else:
                    grid = box_grid(batch['bboxes'][idx[take]],160)
                areas = F.avg_pool2d(grid,2).flatten(1)
                mass = areas.sum(1,keepdim=True)
                require(bool(torch.isfinite(mass).all() & (mass>0).all()),'invalid area')
                output.append((areas/mass) @ feature[n].float().flatten(1).T)
        require(output and bool((slots[1:]>=slots[:-1]).all()),'empty or unordered ROI')
        return torch.cat(output)


def loss(feature,batch,r,projection,mode):
    import torch
    import torch.nn.functional as F
    if not r.anchors.any():
        return None
    dev = feature.device
    with torch.autocast(device_type=dev.type,enabled=False):
        z = F.normalize(projection(pool(feature,batch,r,mode)),dim=1)
        mask = lambda x: torch.as_tensor(x[r.anchors],device=dev)
        logits = (z[torch.as_tensor(r.anchors,device=dev)] @ z.T)/.10
        pos = mask(r.positive)
        per = logits.masked_fill(~mask(r.candidates),-torch.inf).logsumexp(1)
        per = per-logits.masked_fill(~pos,0.).sum(1)/pos.sum(1)
        return (mask(r.weights).float()*per).sum()
