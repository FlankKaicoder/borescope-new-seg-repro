"""Paired TRAIN-only analysis, without a network or a learned quality threshold."""
from geometry import *
from PIL import Image,ImageDraw
from functools import lru_cache
@lru_cache(10)
def asset(pin):
    p=pr/'pairs'/pin
    need(sha(p)==pin,'pixel digest')
    return cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv.IMREAD_UNCHANGED)
def region(image,A,N,f,other,v,p):
    # Exclude all neighboring annotations from the context. 1 to 3 and 4 to 12 pixel bands.
    outer=cv.dilate(f,disk(3))>0
    context=(cv.dilate(f,disk(12))>0)&~outer&~other&v
    rim=outer&(f==0)&v&~other
    fg=(f>0)&v&~other
    x=A.astype('f');y=N.astype('f')
    diff=np.abs(x-y).mean(2)
    ga=cv.cvtColor(A,cv.COLOR_BGR2GRAY).astype('f')
    gn=cv.cvtColor(N,cv.COLOR_BGR2GRAY).astype('f')
    def color(a):
        return np.linalg.norm(a[fg].mean(0)-a[context].mean(0))/np.sqrt(3) if fg.any() and context.any() else np.nan
    def lap(a):
        v0=np.abs(cv.Laplacian(a,cv.CV_32F))
        return mean(v0[fg]),mean(v0[context])
    def edge(a):
        grad=cv.magnitude(cv.Sobel(a,cv.CV_32F,1,0),cv.Sobel(a,cv.CV_32F,0,1))/8
        return mean(grad[rim]),mean(grad[context])
    la,ca=lap(ga);ln,cn=lap(gn)
    ea,ba=edge(ga);en,bn=edge(gn)
    fg0=color(x);fg1=color(y)
    ret=dict(context_n=context.sum(),rim_n=rim.sum(),foreground_n=fg.sum(),change_fore=mean(diff[fg]),
             change_ring=mean(diff[context]),change_rim=mean(diff[rim]),valid_fraction=v[f>0].mean(),
             A_to_ring=fg0,N_to_ring=fg1,color_closer=fg0-fg1,
             texture_gap_A=abs(la-ca),texture_gap_N=abs(ln-cn),texture_closer=abs(la-ca)-abs(ln-cn),
             rim_gradient_A=ea,rim_gradient_N=en,rim_excess=(en-bn)-(ea-ba))
    center=(p.min(0)+p.max(0))/2
    half=np.ptp(p,axis=0)*.65
    for n in (8,16,28,32):
        step=(np.arange(2*n)+.5)/n-1
        X,Y=np.meshgrid(center[0]+step*half[0],center[1]+step*half[1])
        xx=np.floor(X).astype(int);yy=np.floor(Y).astype(int)
        h,w=f.shape
        inside=(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        yy=yy.clip(0,h-1);xx=xx.clip(0,w-1)
        ok=inside&v[yy,xx]&~other[yy,xx]
        def pool(val):return val.reshape(n,2,n,2).sum((1,3))
        valid=pool(ok)==4
        positive=valid&(pool(f[yy,xx])>=2)
        pure=valid&(pool(f[yy,xx])==4)
        ret.update({f'valid{n}':valid.mean(),f'fg{n}':positive.mean(),f'pure{n}':pure.mean(),
                    f'no_pure{n}':int(not pure.any())})
    return ret
def local():
    q=j(p7/'a03/QUALIFICATION.json')
    c=j(pr/'pairs'/q['inputs']['catalogue'])
    refs=q['rows']
    src={(r['source_id'],int(r['native_label_ordinal'])):r for r in c['records']}
    mfile=p6a/'coverage/analysis-r3/train_geometry_exposures.csv'
    need(sha(mfile)==q['inputs']['geometry'],'reference exposure')
    exp={x['polygon_id']:x for x in rows(mfile)}
    meta=pd.read_csv(pr/'geometry_train.csv',dtype={'key':str}).set_index(['key','ordinal'])
    cuts=pd.read_csv(out/'train_cuts.csv').query("label=='ALL'").set_index('metric')
    result=[]
    for key,group,img,polys in images('train'):
        if not any((key,i) in src for i in range(len(polys))):continue
        masks=[mask(img.shape[:2],p) for _,p,_ in polys];count=np.sum(masks,axis=0)
        for i,(cls,p,_) in enumerate(polys):
            if (key,i) not in src: continue
            info=src[key,i];pid=info['polygon_id'];ref=refs[pid];sc=ref['screen'];hist=exp[pid]
            need(cls==info['class_id']==ref['cls'] and group==info['group_id']==ref['group'] and
                info['n_sha256']==hist['n_sha256'] and ref['source']==key and ref['ordinal']==i,'pair')
            path=p6a/'inputs04/train'/(key+'.json')
            need(sha(path)==info['annotation_sha256'] and info['annotation_ordinal']==i and
                 j(path)['shapes'][i]['points']==info['source_coordinates'] and
                 path.with_suffix('.txt').read_text().splitlines()[i]==info['native_label_line'],'two encodings')
            f=masks[i];other=(count-f)>0
            v=(asset(info['source_valid_mask_sha256'])>0)&(asset(info['n_valid_mask_sha256'])>0)
            N=asset(info['n_sha256'])
            need(v.shape==f.shape and img.shape==N.shape,'identity alignment')
            r=region(key,img,N,f,other,v,p)
            g=meta.loc[key,i]
            item=dict(pid=pid,label=names[cls],key=key,group=group,size=g['size'],repair=ref['repair'],tier=ref['tier'],
                 q1=int(ref['Q1']),q2=int(ref['Q2_candidate']),flag=int(not ref['Q1']),risk=ref['risk'],
                 shift=int('shift' in ref['risk']),weak=int('weak' in ref['risk']),partial=int('partial' in ref['risk']),
                 gain_shift=sc['mae_zero']-sc['mae_best'],delta=sc['fg_mae']-sc['bg_mae'],hist_fg=sc['fg_mae'],
                 hist_bg=sc['bg_mae'],fill=g['fill'],elong=g.elong,
                 lowfill=int(g['fill']<=cuts.loc['fill','q25']),slender=int(g.elong>cuts.loc['elong','q75']),
                 **{k:int(hist[k]) for k in ['exposure42','exposure142','foreground','incomplete_support','bins']},**r)
            result.append(item)
    z=pd.DataFrame(result)
    need(len(z)==521 and z.flag.sum()==51 and z.exposure42.sum()==22437 and z.exposure142.sum()==22618,'exposure')
    table(pr/'quality.csv',z)
def portions(z):
    yield 'overall','ALL',z
    for k in ['label','size','repair','tier','flag','lowfill','slender','q2']:
        for key,x in z.groupby(k):yield k,str(key),x
    for (c,sz),x in z.groupby(['label','size']):yield 'class_size',c+'_'+sz,x
def publish(z):
    out0=[]
    for grouping,label,x in portions(z):
        core=dict(grouping=grouping,level=label,n=len(x),images=x.key.nunique(),groups=x.group.nunique(),
            retained42=(x.exposure42>0).sum(),retained142=(x.exposure142>0).sum(),
            both=((x.exposure42>0)&(x.exposure142>0)).sum(),exposures42=x.exposure42.sum(),exposures142=x.exposure142.sum(),
            flags=x.flag.sum(),shift=x['shift'].sum(),weak=x.weak.sum(),partial=x.partial.sum(),Q1=x.q1.sum(),Q2=x.q2.sum(),
            screen_negative=(x.delta<=0).sum(),supervised_pixels=x.bins.sum(),foreground_pixels=x.foreground.sum(),
            incomplete=x.incomplete_support.sum(),valid_bins42=div(x.bins.sum(),256*x.exposure42.sum()),
            fg_bins42=div(x.foreground.sum(),x.bins.sum()),context_eligible=x.color_closer.notna().sum())
        for k in ['color_closer','texture_closer','rim_excess','change_fore','change_rim','change_ring',
                  'gain_shift','hist_fg','hist_bg','delta','fill','elong','A_to_ring','N_to_ring','texture_gap_A',
                  'texture_gap_N','valid_fraction','rim_gradient_A','rim_gradient_N']:
            vals=x[k].dropna()
            core[k]=vals.median() if len(vals) else None
            if k in ['color_closer','texture_closer','rim_excess']:
                core[k+'_positive']=(vals>0).sum();core[k+'_n']=len(vals)
        for n in [8,16,28,32]:
            for k in ['valid','fg','pure','no_pure']:core[k+str(n)]=x[k+str(n)].mean()
        out0.append(core)
    public('repair_quality',out0)
def spatial(z):
    src=p7/'a03/spatial01/measurements.jsonl'
    need(sha(src)==j(src.with_name('SPATIAL.json'))['measurements'],'A03 readout')
    values=[]
    for x in map(json.loads,src.open()):
        for level,y in [(x['layer'],x),('decoder',x['decoder'])]:
            if y is not None:
                values.append(dict(model=x['model'],layer=level,pid=x['key'],condition=x['condition'],auc=y['auc']))
    d=pd.DataFrame(values).pivot(index=['model','layer','pid'],columns='condition',values='auc').reset_index()
    d=d.merge(z,on='pid',validate='many_to_one')
    need(len(d)==16*517+509,'measurements')
    summaries=[]
    rng=np.random.default_rng(20261213)
    gid={k:i for i,k in enumerate(sorted(z.group.unique()))}
    n=len(gid)
    w=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
    for (model,layer),x in d.groupby(['model','layer']):
        for by,label,y in portions(x):
            if by not in ('label','overall','flag','slender','lowfill','size'):continue
            ci=y.group.map(gid).to_numpy()
            den=w@np.bincount(ci,minlength=n)
            for k in ('a_only','shuffled','shifted'):
                diff=(y.same_source-y[k]).to_numpy()
                num=w@np.bincount(ci,diff,minlength=n)
                delta=num[den>0]/den[den>0]
                summaries.append(dict(model=model,layer=layer,grouping=by,level=label,n=len(y),groups=y.group.nunique(),
                    reference=k,same_median=y.same_source.median(),ref_median=y[k].median(),paired_median=np.median(diff),
                    mean=np.mean(diff),positive=np.mean(diff>0),valid=len(delta),lo=np.quantile(delta,.025),hi=np.quantile(delta,.975)))
    public('repair_features',summaries)
    table(pr/'feature_links.csv',d)
if __name__=='__main__':
    local()
    t=pd.read_csv(pr/'quality.csv')
    publish(t)
    spatial(t)
    print('TRAIN repair verified')
