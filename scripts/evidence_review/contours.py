"""Use stored GT-indexed boundary readouts and add the same statistics from cached masks."""
from common import *
from detections import view,associations
import cv2 as cv
import pandas as pd
cv.setNumThreads(1)
def scores(x,y):
    # Reproduce scripts/pcss_phase7/a04/stats.py, no network or native evaluator.
    def edge(a):
        return (a-cv.erode(a,np.ones((3,3),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0))
    a,b0=edge(x),edge(y)
    for radius in (1,2):
        t=np.arange(-radius,radius+1)**2
        k=(t[:,None]+t[None,:]<=radius**2).astype(np.uint8)
        r=(cv.dilate(b0,k)&a).sum()/a.sum()
        p=(cv.dilate(a,k)&b0).sum()/b0.sum()
        yield 2*r*p/(r+p) if r+p else 0
def read_late(m,s,e,keys):
    _,items,_=view(pr/'dense'/f'{m}_{s}_{e}.pickle')
    a=np.full((296,3),np.nan)
    for x in items:
        hit=associations(x,np.flatnonzero(x['conf']>=.25),'mask')
        if not hit:continue
        gt=unpack(x,'gt');pred=unpack(x,'pred')
        for i,j0 in hit.items():
            ii=keys[str(x['image_id']),int(x['gt_ordinals'][i])]
            a[ii]=[x['mask_iou'][i,j0],*scores(gt[i],pred[j0])]
    return a
def calc():
    gt,groups=roster()
    keys={g:i for i,g in enumerate(sorted(gt))}
    y=np.array([names[int(gt[k]['class_id'])] for k in keys])
    sz=np.array([gt[k]['size_bin'] for k in keys])
    masks={'ALL':y!='',**{k:y==k for k in names},'tiny_Burn':(y=='Burn')&(sz=='tiny'),'tiny_Dent':(y=='Dent')&(sz=='tiny'),'large_corrosion':(y=='corrosion')&(sz=='large')}
    md=pd.read_csv(out/'history_matrix.csv').set_index(['uid','seed'])
    old=rows(out/'history_contrasts.csv')
    samples={};vals=[];bounds=[]
    def load(uid,s,span):
        r=md.loc[uid,s]
        e=int(r[span+'_epoch'])
        key=(uid,s,e)
        if key not in samples:
            task=r.task
            if r.phase in ('P5','P6','P7') or (r.phase=='P8' and r.epochs==50):
                t={'J0':'P5J0','J1':'P5J1','PCSS':'P5J2'}.get(task,task)
                path=(p7/t/'summary01' if r.phase=='P7' else p7/'a04/replay01')/f'{t}_MASTER_{e:03}.npz'
                if r.phase=='P8':path=p8/'formal'/t/'evaluation'/f'{t}_MASTER_{e:03}.npz'
                if not path.exists():return
                with np.load(path) as z:
                    a=z['contours']
                    need(np.array_equal(np.isfinite(a).all(axis=1),z['hits'][0].astype(bool)),'boundary support')
                    require_close(z['fp'][0].sum(),r[span+'_mask_fp'])
                    need(set(z['images'])==set(groups),'image identity')
                    cats=z['pred_cls'][z['order']];fl=z['tp_m'][z['order']]
                    require_close(100*np.mean([aps(fl[cats==i],(y==l).sum()) for i,l in enumerate(names)]),r[span+'_mask_ap50_95'],1e-7)
            else:
                m={'A':'U','B':'Poly','C':'Box'}[task[0]] if r.phase=='P8' else task
                a=read_late(m,s,e,keys)
            require_close(np.isfinite(a[:,0]).sum(),r[span+'_mask_tp'])
            samples[key]=a
        return samples[key]
    for x in old:
        s=int(x['seed']);span=x['span'];k=x['pair']
        if span=='tail6':continue
        if k.startswith('P234:'):
            continue
        if k.startswith(('P5:','P6:','P7:','P8:','P9:')) and k!='P9:Opt-old' and 'PCSS12' not in k:
            a=load(x['arm'],s,span);z=load(x['reference'],s,span)
            if a is None or z is None:continue
            for label,sel in masks.items():
                idx=np.isfinite(a[:,0]);jdx=np.isfinite(z[:,0])
                common=sel&idx&jdx
                dif=a[common]-z[common]
                pop=(np.nan_to_num(a)-np.nan_to_num(z))[sel].mean(0)
                v=dif.mean(0) if len(dif) else np.full(3,np.nan)
                vals.append(dict(pair=k,seed=s,span=span,label=label,n=sel.sum(),common=common.sum(),
                    gained=(idx&~jdx&sel).sum(),lost=(~idx&jdx&sel).sum(),hit_ref=(jdx&sel).sum(),hit_new=(idx&sel).sum(),
                    iou=v[0],BF1_r1=v[1],BF1_r2=v[2],zero_iou=pop[0],zero_BF1_r1=pop[1],zero_BF1_r2=pop[2]))
    public('boundary_pairs',vals)
    y0=pd.read_csv(out/'history_classes.csv').set_index(['uid','seed','span','label'])
    for x in old:
        if not x['pair'].startswith('P234:') or x['span']=='tail6':continue
        for label in names:
            def row(uid):return y0.loc[uid,int(x['seed']),x['span'],label]
            a=row(x['arm']);b0=row(x['reference']);n=int(a['gt'])
            u=int(a.mask_tp);v=int(b0.mask_tp);lo=max(0,u+v-n);hi=min(u,v)
            bounds.append(dict(pair=x['pair'],span=x['span'],seed=x['seed'],label=label,n=n,hit_ref=v,hit_new=u,
                common_min=lo,common_max=hi,gain_min=u-hi,gain_max=u-lo,loss_min=v-hi,loss_max=v-lo))
    public('legacy_bounds',bounds)
if __name__=='__main__':calc()
