"""Offline analyses of archived, post-NMS outputs. No inference or evaluator."""
from common import *
import pickle
import pandas as pd
gt,groups=roster()
def view(f):
    need(sha(f)==f.with_suffix('.sha').read_text(),'private cache')
    with f.open('rb') as h:return pickle.load(h) # locally created by extract.py
def associations(x,ids,dom):
    return {g:int(ids[p]) for g,p in match(x[dom+'_iou'][:,ids],x['target_cls'],x['pred_cls'][ids]).items()}
def curve(records):
    events=defaultdict(lambda:defaultdict(list))
    for i,x in enumerate(records):
        for z,c in enumerate(x['conf']):
            events[float(c)][i].append(z)
    pts=[(0,0,1.01)]
    total=hit=0
    retained=defaultdict(list);oldhits=Counter()
    for score,changed in sorted(events.items(),reverse=True):
        for i,indices in changed.items():
            retained[i].extend(indices)
            ids=np.array(sorted(retained[i]),int)
            total+=len(indices)
            h=len(associations(records[i],ids,'mask'))
            hit+=h-oldhits[i]
            oldhits[i]=h
        pts.append((hit,total-hit,score))
        if total>296+270:break
    return pts
def work(x,details):
    ids=np.flatnonzero(x['conf']>=.25)
    im=str(x['image_id']);gindex=groups[im]
    gtcls=x['target_cls'].astype(int);pc=x['pred_cls'].astype(int)
    hits={k:associations(x,ids,k) for k in ('box','mask')}
    if details:
        truth=unpack(x,'gt');proposed=unpack(x,'pred')
    reg=np.array([gt[im,int(g)]['size_bin']=='tiny' and c==0 for g,c in zip(x['gt_ordinals'],gtcls)])
    region=x['gt_xyxy'][reg]
    lo,hi=region[:,:2],region[:,2:]
    near_lo=lo-.15*(hi-lo);near_hi=hi+.15*(hi-lo)
    kp=[]
    for i,ord_ in enumerate(x['gt_ordinals']):
        c=gtcls[i];true=(pc==c)
        b,m=x['box_iou'][i],x['mask_iou'][i]
        fixed=true&(x['conf']>=.25)
        record=dict(group=gindex,im=im,ordinal=int(ord_),label=names[c],size=gt[im,int(ord_)]['size_bin'])
        for dom,v in [('m',m),('b',b)]:
            ds='mask' if dom=='m' else 'box'
            idx=hits[ds].get(i)
            def best(mask):
                return float(v[mask].max(initial=0))
            possible=true&(v>=.5)
            nn='hit' if idx is not None else (
                'competition' if best(fixed)>=.5 else
                'below_threshold' if possible.any() else
                'wrong_class' if best(~true&(x['conf']>=.25))>=.5 else
                'partial' if best(fixed)>=.1 else 'no_overlap')
            record.update({dom+'_hit':int(idx is not None),dom+'_reason':nn,dom+'_best':best(true),
                           dom+'_best_fixed':best(fixed),dom+'_possible':int(possible.any()),
                           dom+'_conf':float(x['conf'][idx]) if idx is not None else np.nan,
                           dom+'_top':float(x['conf'][possible].max(initial=0)),
                           dom+'_iou':float(v[idx]) if idx is not None else np.nan})
            if details:
                for k in ('area_ratio','extra','missing','seg','loc'):
                    record[f'{dom}_{k}']=np.nan
                if idx is not None:
                    g=truth[i].astype(bool);p=proposed[idx].astype(bool)
                    inter=(p&g).sum();den=int(g.sum())
                    if den:
                        v0=inter/(g|p).sum()
                        need(abs(v0-m[idx])<2e-5,'mask decode')
                        record.update({dom+'_area_ratio':p.sum()/den,dom+'_extra':(p&~g).sum()/den,
                                dom+'_missing':(~p&g).sum()/den,dom+'_seg':v0,dom+'_loc':float(b[idx])})
        kp.append(record)
    errors=[]
    for dom in hits:
        for idx in set(ids)-set(hits[dom].values()):
            iou=x[dom+'_iou'][:,idx];same=gtcls==pc[idx]
            same_overlap=iou[same].max(initial=0);wrong=iou[~same].max(initial=0)
            reason=('duplicate' if same_overlap>=.5 else 'wrong_class' if wrong>=.5 else
                    'partial' if same_overlap>=.1 else 'other_partial' if wrong>=.1 else 'background')
            p=x['pred_xyxy'][idx];center=(p[:2]+p[2:])/2
            nearby=bool(np.any(((center>=near_lo)&(center<=near_hi)).all(1)))
            intersects=bool((x['box_iou'][reg,idx]>=.1).any())
            errors.append(dict(group=gindex,im=im,label=names[pc[idx]],domain=dom,reason=reason,
                           has_tiny=int(reg.any()),near=int(nearby),overlap=int(intersects)))
    return kp,errors
def rank(records,order,tag):
    cats=np.concatenate([x['pred_cls'] for x in records])[order]
    support=np.bincount([int(v['class_id']) for v in gt.values()])
    for dom,field in [('mask','tp_m'),('box','tp')]:
        tp=np.concatenate([x[field] for x in records])[order]
        for c,n in enumerate(support):
            flags=tp[cats==c]
            actual=aps(flags,n)
            ideal=aps(np.sort(flags,axis=0)[::-1],n)
            need(np.all(ideal>=actual-1e-9),'flag ideal')
            rank_index=np.arange(len(flags))[:,None]+1
            fp=rank_index-flags.cumsum(0)
            for k in range(10):
                yield dict(**tag,domain=dom,label=names[c],iou=50+5*k,n=n,detections=len(flags),
                    correct=flags[:,k].sum(),ap=100*actual[k],oracle=100*ideal[k],
                    rank_loss=100*(ideal[k]-actual[k]),fp_before_tp=fp[:,k][flags[:,k]].sum())
def main():
    g=[];fp=[];ranked=[];fr=[];counts=[]
    for r in rows(out/'captures.csv'):
        if r['detailed']!='1':continue
        m=r['method'];s=int(r['seed']);e=int(r['epoch']);best=int(r['is_best'])
        f=pr/'dense'/f'{m}_{s}_{e}.pickle'
        pin,records,order=view(f)
        need(pin==r['source'],f)
        tag=dict(method=m,seed=s,epoch=e,best=best)
        detailed=best or e==200
        a=[];b_=[]
        for x in records:
            left,right=work(x,detailed)
            a+=left;b_+=right
        for dom in ('mask','box'):
            tp=sum(x[dom[0]+'_hit'] for x in a);nf=sum(x['domain']==dom for x in b_)
            counts.append(dict(**tag,domain=dom,tp=tp,fp=nf,fn=len(a)-tp,original_tp=r[dom+'_tp'],original_fp=r[dom+'_fp']))
        g.extend({**tag,**x} for x in a)
        fp.extend({**tag,**x} for x in b_)
        ranked.extend(rank(records,order,tag))
        if detailed:
            fr.extend(dict(**tag,tp=t,fp=u,threshold=h) for t,u,h in curve(records))
            print(m,s,e,len(b_),flush=True)
    table(pr/'gt.csv',g);table(pr/'fp.csv',fp);table(pr/'frontiers.csv',fr)
    public('rank_breakdown',ranked);public('fixed_checks',counts)
    dif=[r for r in counts if r['tp']!=int(r['original_tp']) or r['fp']!=int(r['original_fp'])]
    print('mismatches',len(dif),dif[:2])
if __name__=='__main__': main()
