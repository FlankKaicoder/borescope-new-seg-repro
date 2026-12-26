"""Paired VAL contrasts. No training labels or validation outcomes are used to choose cutpoints."""
from common import *
import pandas as pd
W=draws()
read=lambda name:pd.read_csv(pr/(name+'.csv'))
def summary(x,y=None):
    # x,y aggregate observations by group; ratios pool the two seeds under the same draw.
    v=W@x
    if y is not None:
        d=W@y
        v=np.divide(v,d,out=np.full(v.shape,np.nan),where=d>0)
    return interval(v)
def interval(v):
    boot=v[1:2001];ok=np.isfinite(boot);loo=v[2001:];y=loo[np.isfinite(loo)]
    ci=np.quantile(boot[ok],[.025,.975]) if ok.any() else (np.nan,np.nan)
    return dict(value=v[0],lo=ci[0],hi=ci[1],valid=ok.sum(),loo_min=y.min() if len(y) else np.nan,
                loo_max=y.max() if len(y) else np.nan,loo_reverse=(y*v[0]<0).sum())
def at(t,endpoint):
    return t[t.best==1] if endpoint=='Best' else t[t.epoch==int(endpoint)]
def group_ap():
    cache={};anchors=[]
    pin=j(rr/'pcss_phase9/engineering/FINAL_AUDIT.json')['study']
    for m,s,ep,a in models():
        for span,e in [('Best',ep),('200',200)]:
            if a:f=p8/f'formal/{a}/evaluation/{a}_MASTER_{e:03}_group.npy'
            else:
                f=p9/f'analysis/groups/{pin}/{m}_{s}_{e:03}.npy'
                need(sha(f)==j(f.with_suffix('.json'))['array'],'group pin')
            v=np.load(f)
            need(v.shape==(2090,2,9,3) and np.isfinite(v[1:2001,0,:2,0]).sum(0).tolist()==[1740,1995],'cached folds')
            cache[m,s,span]=v*100
            anchors.append(dict(method=m,seed=s,span=span,epoch=e,digest=sha(f)))
    public('group_inputs',anchors)
    result=[]
    for (m,b0),span in product(pairs(),['Best','200']):
        delta=[cache[m,s,span]-cache[b0,s,span] for s in seeds]
        for k,d,i in product(range(9),range(2),range(3)):
            z=[x[:,d,k,i] for x in delta];v=(z[0]+z[1])/2
            result.append(dict(pair=m+'-'+b0,span=span,domain=['mask','box'][d],label=['ALL','noTip',*names][k],
                       metric=['AP','AP50','AP75'][i],s42=z[0][0],s142=z[1][0],**interval(v)))
    public('paired_ap',result)
    interaction=[]
    for span in ('Best','200'):
        delta=[cache['SP',s,span]-cache['S1',s,span]-cache['P0',s,span]+cache['J0',s,span] for s in seeds]
        for k,d,i in product(range(9),range(2),range(3)):
            z=[x[:,d,k,i] for x in delta]
            interaction.append(dict(span=span,domain=['mask','box'][d],label=['ALL','noTip',*names][k],
                metric=['AP','AP50','AP75'][i],s42=z[0][0],s142=z[1][0],**interval((z[0]+z[1])/2)))
    public('interaction',interaction)
def load():
    g=read('gt')
    v=pd.read_csv(pr/'geometry_val.csv',dtype={'key':str})
    v['im']=[sha(x.encode()) for x in v.key]
    g=g.merge(v[['im','ordinal','label','size','fill','elong','rel','effective_width640','other_any','keep80','cnr']],
              on=['im','ordinal','label','size'],how='left',validate='many_to_one')
    need(g.fill.notna().all() and len(g)==170*296,'GT linkage')
    return g,read('fp')
def make_strata(q):
    t=pd.read_csv(out/'train_cuts.csv')
    cuts={(r.label,r.metric):r for r in t.itertuples()}
    c=q.label.to_numpy();sz=q['size'].to_numpy()
    yield 'ALL',np.ones(len(q),bool)
    for label in names:yield label,c==label
    for size in ['tiny','small','medium','large']:
        yield size,sz==size
    for label,size in [('Burn','tiny'),('Dent','tiny'),('corrosion','large')]:
        yield size+'_'+label,(c==label)&(sz==size)
    for k in ('fill','elong','effective_width640','rel','cnr'):
        x=q[k].to_numpy()
        for label in ('ALL','Crack'):
            # Overall quartiles and within-Crack median for the small exploratory subset.
            r=cuts[label,k]
            if label=='ALL':
                for i,(lo,hi) in enumerate(zip([-np.inf,r.q25,r.q50,r.q75],[r.q25,r.q50,r.q75,np.inf])):
                    yield k+'_Q'+str(i+1),(x>lo)&(x<=hi)
            else:
                yield 'Crack_'+k+'_low',(x<=r.q50)&(c==label)
                yield 'Crack_'+k+'_high',(x>r.q50)&(c==label)
    yield 'box_other',q.other_any.to_numpy()>0
    yield 'box_clean',q.other_any.to_numpy()==0
def gt_contrasts(g,fp):
    strict=[];diff=[];regional=[];trajectory=[];bp=[];errors=[]
    for span in ['Best','200','50','100','150','175','180','185','190','195']:
        part=at(g,span)
        matrices={}
        for m,x in part.groupby('method'):
            q=x.sort_values(['seed','im','ordinal']).reset_index(drop=True)
            need(len(q)==592 and q.seed.iloc[296]==142,'seed tie')
            matrices[m]=q
        q=matrices['J0']
        need(all(q[['group','im','ordinal','label','seed']].equals(x[['group','im','ordinal','label','seed']]) for x in matrices.values()),'paired keys')
        strata=dict(make_strata(q));groups=q.group.to_numpy();seed=q.seed.to_numpy()
        flags=at(fp,span)
        for m,b0 in pairs():
            a,z=matrices[m],matrices[b0]
            task=dict(pair=m+'-'+b0,span=span)
            dh=a.m_hit.to_numpy()-z.m_hit.to_numpy()
            for cov in ('ALL','Crack','tiny_Burn','corrosion'):
                mask=strata[cov]
                for s in seeds:
                    ids=mask&(seed==s)
                    trajectory.append(dict(**task,seed=s,stratum=cov,gt=ids.sum(),net=dh[ids].sum(),
                        gained=(dh[ids]>0).sum(),lost=(dh[ids]<0).sum(),
                        mean_best_iou_delta=(a.m_best-z.m_best)[ids].mean(),
                        mean_top_delta=(a.m_top-z.m_top)[ids].mean()))
            if span not in ('Best','200'):continue
            for side,dm in [('m','mask'),('b','box')]:
                aa=a[side+'_hit'].to_numpy();zz=z[side+'_hit'].to_numpy()
                for stratum,sel in strata.items():
                    if not sel.any():continue
                    u=groups[sel];delta=(aa-zz)[sel]
                    w=np.bincount(u,minlength=89)
                    change=summary(np.bincount(u,delta*100,minlength=89),w)
                    strict.append(dict(**task,domain=dm,stratum=stratum,n=len(u)//2,groups=(w>0).sum(),
                        hit_ref=zz[sel].sum()/2,hit_new=aa[sel].sum()/2,gained=(delta>0).sum()/2,lost=(delta<0).sum()/2,
                        net42=delta[seed[sel]==42].sum(),net142=delta[seed[sel]==142].sum(),**change))
                    if stratum not in ('ALL',*names,'Crack_fill_low','Crack_fill_high','tiny_Burn'):continue
                    for metric in ('iou','conf','area_ratio','extra','missing','seg','loc','best','top','possible','best_fixed'):
                        k=side+'_'+metric
                        v=(a[k]-z[k]).to_numpy()
                        good=sel&np.isfinite(v)
                        if not good.any():continue
                        ix=groups[good];den=np.bincount(ix,minlength=89)
                        res=summary(np.bincount(ix,v[good],minlength=89),den)
                        diff.append(dict(**task,matched_on=dm,stratum=stratum,metric=metric,observations=good.sum(),
                            groups=(den>0).sum(),ref=z.loc[good,k].mean(),new=a.loc[good,k].mean(),
                            s42=np.nanmean(v[good&(seed==42)]) if (good&(seed==42)).any() else np.nan,
                            s142=np.nanmean(v[good&(seed==142)]) if (good&(seed==142)).any() else np.nan,**res))
                for c in ['ALL',*names]:
                    for typ,base in [('FP',flags[flags.domain==dm]),('FN',part[part[side+'_hit']==0])]:
                        if c!='ALL':base=base[base.label==c]
                        k='reason' if typ=='FP' else side+'_reason'
                        def values(h):
                            r=base[base.method==h]
                            return Counter(r[k]),np.bincount(r.group,minlength=89)/2
                        t,x=values(m);r,y=values(b0)
                        rec=dict(**task,domain=dm,label=c,type=typ,reference=y.sum(),new=x.sum(),**summary(x-y))
                        for v in ['wrong_class','partial','below_threshold','no_overlap','competition','duplicate','background','other_partial']:
                            rec[v]=(t[v]-r[v])/2
                        errors.append(rec)
            for s in seeds:
                f=flags[(flags.domain=='mask')&(flags.seed==s)]
                r=strata['tiny_Burn']&(seed==s)
                gained=set(q.im[r&(dh==1)])
                for region in ['has_tiny','near','overlap']:
                    for method in [b0,m]:
                        sub=f[(f.method==method)&(f[region]==1)]
                        regional.append(dict(**task,seed=s,method=method,region=region,net_hits=dh[r].sum(),
                            fp=len(sub),fp_burn=(sub.label=='Burn').sum(),on_gained_images=sub.im.isin(gained).sum()))
            # Direct paired comparison of the low- and high-fill Crack response.
            for k in ['fill','effective_width640','elong','rel']:
                for metric in ['m_hit','m_best','b_hit','m_top']:
                    v=(a[metric]-z[metric]).to_numpy()
                    results=[]
                    for lev in ['low','high']:
                        mask=strata['Crack_'+k+'_'+lev]
                        den=W@np.bincount(groups[mask],minlength=89)
                        num=W@np.bincount(groups[mask],v[mask],minlength=89)
                        results.append(np.divide(num,den,out=np.full(len(den),np.nan),where=den>0))
                    bp.append(dict(**task,covariate=k,metric=metric,low=results[0][0],high=results[1][0],
                                   **interval(results[0]-results[1])))
    for k,data in [('geometry_recall',strict),('instance_pairs',diff),('tiny_burn_fp',regional),
                   ('crack_interaction',bp),('error_changes',errors),('time_hits',trajectory)]:
        public(k,data)
def score_frontiers():
    output=[]
    for span in ['Best','200']:
        g=at(read('frontiers'),span)
        groups={(m,s):z for (m,s),z in g.groupby(['method','seed'])}
        for (m,b0),s in product(pairs(),seeds):
            a=groups[m,s];z=groups[b0,s]
            for which,targets in [('tp',[120,140,150,160,170]),('fp',[40,60,80,100])]:
                for target in targets:
                    def find(q):
                        if which=='tp':
                            r=q[q.tp==target]
                            if len(r):return int(r.fp.min())
                        else:return int(q[q.fp<=target].tp.max())
                    u=find(a);v=find(z)
                    output.append(dict(pair=m+'-'+b0,span=span,seed=s,fixed=which,target=target,ref=v,new=u,
                                  change=u-v if u is not None and v is not None else None))
    public('equal_budget',output)
def main():
    group_ap()
    g,f=load()
    gt_contrasts(g,f)
    score_frontiers()
    print('verified paired')
if __name__=='__main__':main()
