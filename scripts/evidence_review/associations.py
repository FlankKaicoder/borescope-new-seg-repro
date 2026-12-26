"""Exploratory within-class trends. All fits here are summaries of observations, never rules."""
from common import *
import pandas as pd
from paired import group_ap,load,at,W,interval
def trends():
    g,_=load()
    res=[];both=[]
    for span in ['Best','200']:
        q=at(g,span).set_index(['method','seed','im','ordinal']).sort_index()
        u=q.loc['U'];geom=u.loc[42]
        xkey=['fill','elong','rel','effective_width640','cnr','other_any']
        feat=geom[xkey].copy()
        for k in xkey[1:4]:feat[k]=np.log(feat[k])
        need(feat.notna().all().all(),'missing geometry')
        # Standardise using frozen TRAIN distributions only. No score or class heuristics.
        t=pd.read_csv(pr/'geometry_train.csv')
        for k in xkey[1:4]:t[k]=np.log(t[k])
        v=((feat-t[xkey].mean())/t[xkey].std()).to_numpy()
        group=geom.group.to_numpy()
        for m,b0 in pairs():
            a=q.loc[m];z=q.loc[b0];key=m+'-'+b0
            need(u.index.equals(a.index) and u.index.equals(z.index),'same GT')
            for l in ['ALL',*names]:
                for c,h in product([-1,0,1],repeat=2):
                    sel=(a.b_hit-z.b_hit==c)&(a.m_hit-z.m_hit==h)
                    if l!='ALL':sel&=a.label==l
                    both.append(dict(pair=key,span=span,label=l,box_delta=c,mask_delta=h,
                                    n42=sel.loc[42].sum(),n142=sel.loc[142].sum(),mean=sel.sum()/2))
            for y in ['m_best','m_hit','b_best','b_hit','m_top']:
                d=a[y]-z[y]
                delta=.5*(d.loc[42]+d.loc[142]).to_numpy()
                # Residualise BOTH sides on the seven classes, then compute one slope at a time.
                # Re-estimate all class means in each draw using weighted sufficient statistics.
                for j,k in enumerate(xkey):
                    x=v[:,j];num=np.zeros(len(W));den=num.copy()
                    for l in names:
                        ix=(geom.label==l).to_numpy()
                        X=x[ix];Y=delta[ix];G=group[ix]
                        def sums(w):return W@np.bincount(G,weights=w,minlength=89)
                        n=np.maximum(sums(np.ones(len(X))),1)
                        num+=sums(X*Y)-sums(X)*sums(Y)/n
                        den+=sums(X**2)-sums(X)**2/n
                    res.append(dict(span=span,pair=key,target=y,variable=k,**interval(num/den)))
    public('within_class_slopes',res);public('joint_switches',both)
def repair():
    t=pd.read_csv(pr/'feature_links.csv')
    # Fixed diagnostics, including historical quality tiers. No optimisation of a decision boundary.
    out0=[]
    for model,l in [('raw','rgb'),('T05','proto_cv2'),('T05','decoder')]:
        z=t[(t.model==model)&(t.layer==l)].copy()
        z['inner_more']=z.change_fore>z.change_ring
        z['color_improves']=z.color_closer>0
        z['texture_improves']=z.texture_closer>0
        z['rim_clear']=z.rim_excess<=0
        z['pure_support']=z.pure16>0
        z['historical_Q1']=z.q1>0
        z['historical_Q2']=z.q2>0
        for ref in ['a_only','shuffled','shifted']:
            for gate in ['historical_Q1','historical_Q2','inner_more','color_improves','texture_improves','rim_clear','pure_support']:
                for state in (0,1):
                    w=z[z[gate]==state]
                    if w.empty:continue
                    v=w.same_source-w[ref]
                    out0.append(dict(model=model,layer=l,reference=ref,check=gate,pass_check=state,
                        n=len(v),groups=w.group.nunique(),median=v.median(),mean=v.mean(),positive=(v>0).mean()))
    public('quality_links',out0)
def audit():
    z=pd.read_csv(out/'repair_quality.csv')
    a=pd.read_csv(out/'p9_roi_exposure.csv')
    for s in seeds:
        for m in ['P0','A0','SP']:
            yy=a[(a.seed==s)&(a.method==m)].sort_values('decoder_label').targets
            require_close(yy,z.loc[z.grouping=='label','exposures'+str(s)])
    q=pd.read_csv(out/'history_matrix.csv')
    for t in ['P8.A01','P8.A02','P8.B01','P8.B02','P8.C01','P8.C02','P9.J0','P9.S0','P9.S1','P9.P0','P9.A0','P9.SP']:
        for row in q[q.uid==t].itertuples():
            m={'A':'U','B':'Poly','C':'Box'}[row.task[0]] if row.phase=='P8' else row.task
            a0=pd.read_csv(out/'fixed_checks.csv')
            for dom in ['box','mask']:
                y=a0[(a0.seed==row.seed)&(a0.method==m)&(a0.best==1)&(a0.domain==dom)]
                require_close(y.tp.iloc[0],getattr(row,dom+'_tp'))
                require_close(y.fp.iloc[0],getattr(row,dom+'_fp'))
if __name__=='__main__':
    group_ap();trends();repair();audit()
