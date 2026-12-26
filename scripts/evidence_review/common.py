"""Helpers for the offline review. Inputs are never opened for writing."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import os,sys,hashlib,json,re,csv,io
import numpy as np
repo=Path(__file__).resolve().parents[2]
out=repo/'results/evidence_review'
pr=Path(os.environ['REVIEW']).resolve(strict=True)
b=pr.parent/'exp18'
p9=b/'pcss-phase9-yolo11-20261223'
p8=b/'pcss-phase8-20261218'
p7=b/'pcss-phase7-20261215'
p6=b/'pcss-phase6-final-20261214'
p6a=b/'pcss-phase6a-audit-20261213'
rr=repo/'results'
e9=rr/'pcss_phase9/evaluation'
e8=rr/'pcss_phase8/report'
names=['Burn','Crack','Dent','Material missing','Tears','Tip curl','corrosion']
seeds=[42,142]
def need(v,msg):
    if not v: raise ValueError(str(msg))
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else Path(x).read_bytes()).hexdigest()
def j(x):
    return json.loads(Path(x).read_bytes())
def rows(x):
    with Path(x).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,data):
    path=Path(path)
    need(path.resolve().is_relative_to(pr) or path.resolve().is_relative_to(out),'destination')
    path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,str):data=data.encode()
    if not path.exists() or path.read_bytes()!=data:
        temp=path.with_suffix(path.suffix+'.tmp')
        temp.write_bytes(data)
        temp.replace(path)
def table(path,records):
    if hasattr(records,'to_csv'):
        s=records.to_csv(index=False,lineterminator='\n',float_format='%.12g')
    else:
        records=list(records)
        buf=io.StringIO()
        wr=csv.DictWriter(buf,fieldnames=list(records[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(records)
        s=buf.getvalue()
    save(path,s.encode('utf-8-sig'))
def public(key,data):
    table(out/(key+'.csv'),data)
def require_close(x,y,tol=2e-10):
    need(np.allclose(x,y,rtol=0,atol=tol),('difference',np.max(np.abs(np.array(x)-np.array(y)))))
def roster():
    gt=rows(p6a/'distribution/val_gt_instance_audit.csv')
    d={(sha(r['stem'].encode()),int(r['gt_index'])):r for r in gt}
    groups={k[0]:r['near_duplicate_group_id'] or 'singleton_'+k[0] for k,r in d.items()}
    ids={x:i for i,x in enumerate(sorted(set(groups.values())))}
    need(len(ids)==89 and len(groups)==154 and len(d)==296,'frozen VAL')
    return d,{im:ids[g] for im,g in groups.items()}
def draws():
    x=np.random.default_rng(20261213).integers(89,size=(2000,89))
    a=np.zeros_like(x)
    np.add.at(a,(np.arange(2000)[:,None],x),1)
    all_=np.vstack([np.ones((1,89),int),a,1-np.eye(89,dtype=int)])
    need(sha(all_.astype('<i8').tobytes())==j(rr/'pcss_phase9/engineering/SAMPLING.json')['samples'],'resampling')
    return all_
def models():
    for r in rows(e8/'matrix.csv'):
        a=r['arm'][3:]
        if r['arm'].startswith('P8') and r['horizon']=='200':
            yield {'A':'U','B':'Poly','C':'Box'}[a[0]],int(r['seed']),int(r['best_epoch']),a
    for r in rows(e9/'endpoints.csv'):
        if r['method']!='legacy' and r['role']=='MASTER' and r['span']=='best':
            yield r['method'],int(r['seed']),int(r['epochs']),None
def pairs():
    return [('Box','U'),('Poly','U'),('Poly','Box'),('S0','J0'),('S1','J0'),('S1','S0'),
            ('A0','S1'),('A0','J0'),('SP','A0'),('SP','J0'),('P0','J0'),('SP','S1'),('SP','P0')]
def aps(tp,n):
    tp=np.asarray(tp)
    if not len(tp):return np.zeros(10)
    good=tp.cumsum(0)
    p=good/np.arange(1,len(good)+1)[:,None]
    r=good/n
    grid=np.linspace(0.,1.,101)
    def one(x,y):
        y=np.r_[1.,y,0.,0.]
        return np.trapezoid(np.interp(grid,np.r_[0.,x,x[-1],1.],np.maximum.accumulate(y[::-1])[::-1]),grid)
    return np.array([one(x,y) for x,y in zip(r.T,p.T)])
def match(ious,gt,pred,t=.5):
    # Identical to tools/exp18/validation.py native_match_identities.
    v=ious*(gt[:,None]==pred[None,:])
    q=np.array(np.nonzero(v>=t)).T
    if len(q)>1:
        q=q[v[q[:,0],q[:,1]].argsort()[::-1]]
        q=q[np.unique(q[:,1],return_index=True)[1]]
        q=q[np.unique(q[:,0],return_index=True)[1]]
    return dict(q.tolist())
def unpack(x,kind):
    return np.unpackbits(x[kind+'_mask_bits'],bitorder='little').reshape(x[kind+'_mask_shape'])
