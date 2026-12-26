"""Diagnostics on stored prediction tables and overlap matrices only."""
from common import *
from detections import view
from paired import load,make_strata,summary,interval,W
import pandas as pd
def read(n):return pd.read_csv(out/(n+'.csv'))
def time_series():
    raw=read('ap_by_threshold')
    ap=['ap']+['AP'+str(i) for i in range(50,100,5)]
    z=raw.groupby(['method','seed','domain','epoch'],as_index=False)[ap].mean()
    z['label']='ALL'
    a=pd.concat([raw,z]).set_index(['method','domain','label','epoch','seed'])[ap]
    c=[];q=[];summ=[]
    r=read('rank_breakdown')
    r=r.rename(columns={'iou':'threshold'})
    for m,b0 in pairs():
        delta=(a.loc[m]-a.loc[b0]).reset_index()
        pair=m+'-'+b0
        delta['pair']=pair;c.append(delta)
        for (d,l),g in delta.groupby(['domain','label']):
            for t0,t1 in [(5,200),(5,50),(55,100),(105,150),(155,200),(175,200),(200,200)]:
                s=g[(g.epoch>=t0)&(g.epoch<=t1)]
                by=s.pivot(index='epoch',columns='seed',values='ap')
                summ.append(dict(pair=pair,domain=d,label=l,start=t0,end=t1,points=len(by),
                    both_pos=(by>0).all(axis=1).sum(),both_neg=(by<0).all(axis=1).sum(),
                    mean_positive=(by.mean(axis=1)>0).sum(),s42=by[42].mean(),s142=by[142].mean(),
                    **s[ap].mean().to_dict()))
    public('aligned_epochs',pd.concat(c));public('aligned_windows',summ)
    fields=['correct','ap','oracle','rank_loss','fp_before_tp']
    for span in ('Best','200'):
        x=r[r.best==1] if span=='Best' else r[r.epoch==200]
        def collapse(data,keys):
            y=data.groupby(keys,as_index=False)[fields].mean()
            y['threshold']='AP'
            return pd.concat([data,y],ignore_index=True)
        q0=collapse(x,['method','domain','seed','label'])
        all_=q0.groupby(['method','domain','seed','threshold'],as_index=False)[fields].mean()
        all_['label']='ALL'
        v=pd.concat([q0,all_]).set_index(['method','seed','domain','label','threshold'])[fields]
        for m,b0 in pairs():
            y=(v.loc[m]-v.loc[b0]).reset_index()
            y['pair']=m+'-'+b0;y['span']=span
            require_close(y.ap,y.oracle-y.rank_loss,2e-8)
            q.append(y)
    pub=pd.concat(q)
    public('rank_deltas',pub)
    agg=pub.groupby(['pair','span','domain','label','threshold'],as_index=False)[fields].mean()
    agg['threshold']=agg.threshold.astype(str).replace({'50':'AP50','75':'AP75'})
    matched=agg.merge(read('paired_ap').rename(columns={'metric':'threshold'}))
    need(len(matched)==13*2*2*8*3,len(matched))
    require_close(matched.ap,matched.value,2e-7)
    public('rank_summary',matched)
def thresholds():
    # Match original flags exactly. Newly counted pairs below are descriptive, never new model outputs.
    gt,_=load()
    details=[];burn=[]
    for m,s,e,_ in models():
        for span,ep in [('Best',e),('200',200)]:
            _,rec,_=view(pr/'dense'/f'{m}_{s}_{ep}.pickle')
            for x in rec:
                im=str(x['image_id'])
                y=x['target_cls'];z=x['pred_cls'];conf=x['conf']
                ids=x['gt_ordinals'];v=x['mask_iou']
                marks={}
                for level in [50,75,80,85]:
                    for cut in [0,25]:
                        k=np.flatnonzero(conf>=cut/100)
                        h=match(v[:,k],y,z[k],np.float32(level/100))
                        bright={i:k[o] for i,o in h.items()}
                        if cut==0:
                            need(set(bright.values())==set(np.where(x['tp_m'][:,(level-50)//5])[0]),'flag identity')
                        if cut==25 and level==50:
                            fp=np.array(sorted(set(k)-set(bright.values())),int)
                            for i in np.where(y==0)[0]:
                                a=x['gt_xyxy'][i];lo=a[:2];hi=a[2:]
                                box=x['pred_xyxy'][fp];mid=(box[:,:2]+box[:,2:])/2
                                near=((mid>=lo-.15*(hi-lo))&(mid<=hi+.15*(hi-lo))).all(axis=1)
                                ov=x['box_iou'][i,fp]>=.1
                                burn.append([m,s,span,im,ids[i],int(i in h),int(near.sum()),int(ov.sum()),int((ov&(z[fp]==0)).sum())])
                        marks[f'{cut}_{level}']=bright
                for i,o in enumerate(ids):
                    details.append(dict(method=m,seed=s,span=span,im=im,ordinal=o,**{k:int(i in v0) for k,v0 in marks.items()}))
    df=pd.DataFrame(details)
    gt=gt[gt.best==1].copy()
    gt=gt[gt.method=='U'].sort_values(['seed','im','ordinal']).reset_index(drop=True)
    keys=['seed','im','ordinal']
    dense=df.set_index(['method','span']+keys).sort_index()
    need(len(df)==18*2*296,'identity')
    grp=gt.group.to_numpy();idx=pd.MultiIndex.from_frame(gt[keys]);seed=gt.seed.to_numpy()
    strata=dict(make_strata(gt));zz=[];cc=[]
    for span in ('Best','200'):
        for m,b in pairs():
            a=dense.loc[m,span].reindex(idx);r=dense.loc[b,span].reindex(idx)
            need(a.notna().all().all() and r.notna().all().all(),'ordinal')
            for col in a:
                cut,l=map(int,col.split('_'))
                d=(a[col]-r[col]).to_numpy()
                for k,sel in strata.items():
                    if k not in ('ALL',*names,'Crack_fill_low','Crack_fill_high','tiny_Burn') and (cut!=0 or l!=75):continue
                    t=dict(span=span,pair=m+'-'+b,level=l,cut=cut,stratum=k,n=sel.sum()//2,
                        hit_ref=r[col].to_numpy()[sel].sum()/2,hit_new=a[col].to_numpy()[sel].sum()/2,
                        gained=(d[sel]>0).sum()/2,lost=(d[sel]<0).sum()/2,
                        net42=d[sel&(seed==42)].sum(),net142=d[sel&(seed==142)].sum())
                    den=np.bincount(grp[sel],minlength=89)
                    zz.append(dict(**t,**summary(np.bincount(grp[sel],d[sel]*100,minlength=89),den)))
                if cut==0 and l==75:
                    for k in ('fill','elong','rel','cnr','effective_width640'):
                        def est(sel):
                            num=W@np.bincount(grp[sel],d[sel]*100,minlength=89)
                            den=W@np.bincount(grp[sel],minlength=89)
                            return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
                        u,v=[est(strata['Crack_'+k+'_'+g]) for g in ('low','high')]
                        cc.append(dict(pair=m+'-'+b,span=span,metric=k,low=u[0],high=v[0],**interval(u-v)))
    public('threshold_hits',zz);public('crack_high_iou',cc)
    # Per-GT incidences, not unique FP counts. One FP can be near multiple true burns.
    y=pd.DataFrame(burn,columns=['method','seed','span','im','ordinal','hit','near','overlap','burn_overlap'])
    z=gt.loc[strata['tiny_Burn'],keys]
    y=y.merge(z,on=keys,validate='many_to_one').set_index(['method','span','seed','im','ordinal']).sort_index()
    rr=[]
    for (m,b),s,sp in product(pairs(),seeds,['Best','200']):
        a=y.loc[m,sp,s];r=y.loc[b,sp,s]
        need(a.index.equals(r.index),'burn identity')
        for name,k in [('gained',a.hit>r.hit),('lost',a.hit<r.hit),('unchanged',a.hit==r.hit)]:
            for field in ('overlap','near','burn_overlap'):
                rr.append(dict(pair=m+'-'+b,seed=s,span=sp,subset=name,criterion=field,n=k.sum(),
                      ref=r[field][k].sum(),new=a[field][k].sum(),more=(a[field][k]>r[field][k]).sum(),less=(a[field][k]<r[field][k]).sum()))
    public('tiny_burn_pairs',rr)
if __name__=='__main__':
    time_series();thresholds()
