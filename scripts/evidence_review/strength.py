"""Scalar summaries of stored gradient probes. No tensors, optimisation or model operations."""
from common import *
import pandas as pd
def source(k):return pd.read_csv(e9/'training'/(k+'.csv'))
def stats(g):
    v=g.weighted.dropna()
    c=g.cosine.dropna()
    q=dict(positions=len(g),n=len(v),p10=v.quantile(.1),median=v.median(),p90=v.quantile(.9),maximum=v.max(),
        cosine_n=len(c),opposing=(c<0).sum(),mean_cosine=c.mean(),cos_median=c.median(),above1=(v>1).sum())
    for k in ['clip','update_norm','aux_after_clip','raw_ratio']:
        if k in g:q['median_'+k]=g.loc[g.weighted.notna(),k].median()
    return q
def windows(t):
    for name,v in [('all',t),('start',t[t.u<=106]),('middle',t[(t.u>106)&(t.u<=3140)]),('late',t[t.u>3140])]:
        if len(v):yield name,v
def calc():
    s=source('sparse_ratios')
    need(len(s[['method','seed','u']].drop_duplicates())==110,'probes')
    s['aux_after_clip']=s.applied_norm*s['clip']
    # Stored norms of the two scaled terms and of their sum refer to identical parameters and graph.
    xy=s[s.method.isin(['SP','A0'])].pivot(index=['seed','method','domain','u'],columns='component',values='applied_norm').reset_index()
    xy['space']=xy.A.fillna(xy.AN)
    xy=xy.dropna(subset=['space','S1','joint']).copy()
    xy['cosine']=(xy.joint**2-xy.S1**2-xy.space**2)/(2*xy.S1*xy.space)
    need((xy.cosine.abs()<=1.0001).all(),'geometry of component norms')
    xy['weighted']=xy.space/xy.S1
    public('aux_angles',xy[['method','seed','u','domain','cosine','S1','space','joint']])
    summaries=[]
    for z in [s,xy.assign(component='space_vs_S1')]:
        for (m,d,c),g in z.groupby(['method','domain','component']):
            for w,v in windows(g):
                for seed,a in [('both',v),*v.groupby('seed')]:
                    summaries.append(dict(method=m,component=c,domain=d,window=w,seed=seed,**stats(a)))
    public('gradient_stages',pd.DataFrame(summaries))
    x=source('gradient_calibration')
    ca=[]
    for (fam,mode,d),v in x.groupby(['family','mode','domain']):
        for q,xx in [('all',v),('regular',v[v.regular])]:
            ca.append(dict(family=fam,mode=mode,domain=d,sample=q,**stats(xx)))
    public('gradient_frozen',ca)
    va=source('virtual_adamw')
    a=va[(va.domain=='native')&(va.method=='J0')][['seed','epoch','u','native_step','clip']].rename(columns={'clip':'clip0','native_step':'base'})
    est=va[(va.domain=='native')&(va.method!='J0')].merge(a,on=['seed','epoch','u'],validate='many_to_one')
    v=[]
    for m,g in est.groupby('method'):
        ratio=g.difference_J0/g.base.replace(0,np.nan)
        v.append(dict(method=m,n=ratio.count(),clip_ratio=(g['clip']/g.clip0).median(),
             step_norm_ratio=(g.native_step/g.base.replace(0,np.nan)).median(),
             rel_displacement_median=ratio.median(),rel_displacement_p90=ratio.quantile(.9),rel_displacement_max=ratio.max()))
    public('virtual_steps',v)
    for name in ['training_exposure','anchor_exposure','roi_exposure','training_resources']:
        d=source(name)
        public('p9_'+name,d)
    data=[]
    for p in sorted((rr/'pcss_phase8').glob('*/formal/OBSERVATIONS.csv')):
        for r in rows(p):
            for dom in ['backbone','p3']:
                data.append(dict(method='Box' if r['arm'][0]=='C' else 'Poly',seed=int(r['seed']),u=int(r['step']),
                    domain=dom,cosine=float(r[dom+'_cosine']),weighted=float(r[dom+'_scaled_ratio']),clip=float(r['postclip'])/float(r['preclip'])))
    g=pd.DataFrame(data);ls=[]
    for (m,d),a0 in g.groupby(['method','domain']):
        for w,v in windows(a0):
            ls.append(dict(method=m,domain=d,window=w,**stats(v)))
    public('p8_strength',ls)
    c=pd.read_csv(next((rr/'pcss_phase2').rglob('c3_c4_training_steps.csv')),low_memory=False)
    c=c[(c.arm=='c4')&c['dynamic.raw_pcss_over_yolo'].notna()]
    need(len(c)==3901,'dynamic active')
    r=[]
    for a,b0 in [(1,200),(1,50),(51,100),(101,150),(151,200)]:
        v=c[c.epoch.between(a,b0)];u=v['dynamic.raw_pcss_over_yolo']
        r.append(dict(start=a,end=b0,n=len(v),raw_median=u.median(),raw_max=u.max(),cap_lowered=(v['dynamic.lambda_eff']<24).sum(),
            effective_lambda=v['dynamic.lambda_eff'].median(),median=v['dynamic.weighted_pcss_over_yolo'].median()))
    public('c4_strength',r)
if __name__=='__main__':calc()
