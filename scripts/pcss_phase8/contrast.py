"""Offline working points, cross-fitted thresholds and per-GT changes. No model imports."""
import csv
import hashlib
import os
from pathlib import Path
import numpy as np

from .evaluate import c,run,OUT,TASKS,save
from tools.exp18.common import digest,require,sha256

GEOMETRY='69a2eb10f44eede73d3ecbeba656ce5c53ee4ef21b427999ea4e5fc3068e879b'
POINTS=run.stats.POINTS
P7=Path(os.environ['P7_ARCH'])
DEST=Path(os.environ['P8_ARCH'])/'evaluation'
DIST=P7.parent/'pcss-phase6a-audit-20261213/distribution'


def geometry(table):
    gt,groups,sizes,keys=table
    p=DIST/'instances.csv'
    require(sha256(p)==GEOMETRY,'geometry pin')
    found={}
    links={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==1562 and {r['split'] for r in rows}=={'train','val'},'frozen geometry')
    for r in rows:
        if r['split']!='val':
            continue
        i=hashlib.sha256(r['image_id'].encode()).hexdigest()
        n=int(r['polygon_ordinal'])
        require((i,n) not in found and int(r['class_id'])==gt[i][n] and sizes[i,n]==r['size_bin']
                and links.setdefault(r['group'],groups[i])==groups[i],'ordinal/class/size/group')
        found[i,n]=r
    require(len(set(links.values()))==len(links)==89 and set(keys)==found.keys(),'group aliases')
    strata={}
    for k,sel,expected in (
        ('tiny_burn',lambda r:r['class_id']=='0' and r['size_bin']=='tiny',(31,12,31)),
        ('sparse_crack',lambda r:r['class_id']=='1' and float(r['fill'])<.25,(32,25,22)),
        ('large_corrosion',lambda r:r['class_id']=='6' and r['size_bin']=='large',(116,89,19))):
        a=[r for r in rows if r['split']=='train' and sel(r)]
        b=[j for j,key in enumerate(keys) if sel(found[key])]
        require((len(a),len(set(r['group'] for r in a)),len(b))==expected,k+' definition')
        strata[k]=b
    return found,strata


def thresholds(records):
    gt=sum(len(d['target_cls']) for d in records.values())
    target=int(np.floor(125*gt/296+.5))
    curve=c.b01.frontier(records)
    curve.append(dict(conf_ge=float(np.nextafter(np.float32(1),np.float32(2))),tp=0,fp=0))
    result=[.25,min(curve,key=lambda v:(abs(v['tp']-target),v['fp'],-v['conf_ge']))['conf_ge']]
    for full in (93,70):
        cap=full*len(records)//154
        result.append(min((v for v in curve if v['fp']<=cap),
                    key=lambda v:(-v['tp'],v['fp'],-v['conf_ge']))['conf_ge'])
    return result


def counts(tp,fp,gt):
    return dict(tp=tp,fp=fp,fn=gt-tp,precision=tp/(tp+fp) if tp+fp else None,recall=tp/gt)


def cross(records,groups,plan):
    audits=[]
    pooled=np.zeros((4,2),dtype=int)
    for i in range(5):
        cal={k:v for k,v in records.items() if plan[groups[k]]!=i}
        held={k:v for k,v in records.items() if plan[groups[k]]==i}
        truth=sum(len(d['target_cls']) for d in held.values())
        for j,t in enumerate(thresholds(cal)):
            tp=fp=0
            for d in held.values():
                ids=np.flatnonzero(d['conf']>=t)
                n=len(c.b01.match(d,ids))
                tp+=n
                fp+=len(ids)-n
            pooled[j]+=[tp,fp]
            audits.append(dict(fold=i,point=POINTS[j],threshold=t,images=len(held),gt=truth,**counts(tp,fp,truth)))
    return audits,{p:counts(*pooled[j].tolist(),296) for j,p in enumerate(POINTS)}


def endpoint(task,epoch,base,table,plan,geom,private,*,source=None):
    gt,groups,_,keys=table
    source=base/'input01' if source is None else source
    def receipt(mode):
        return c.read(source/'val'/f'validation_{epoch:03d}_MASTER_{mode}.json')['evaluation']
    native=receipt('FIXED')['fixed_counts']['overall']
    rec=run.reduce.prediction(source,epoch,'MASTER',receipt('STANDARD'),table,deep=True,orders=base/'order01')
    cuts=thresholds(rec)
    folds,held=cross(rec,groups,plan)
    position={k:j for j,k in enumerate(keys)}
    values=np.zeros((4,len(keys),4))
    fp=np.zeros(4,dtype=int)
    raw=[]
    for image,d in rec.items():
        truth,pred=(c.b01.unpack(d,side) for side in ('gt','pred'))
        cache={}
        for i,t in enumerate(cuts):
            ids=np.flatnonzero(d['conf']>=t)
            matches=c.b01.match(d,ids)
            fp[i]+=len(ids)-len(matches)
            for g,ordinal in enumerate(d['gt_ordinals']):
                key=image,int(ordinal)
                j=position[key]
                m=geom[key]
                p=matches.get(g)
                if p is not None:
                    if (g,p) not in cache:
                        cache[g,p]=(1.,float(d['mask_iou'][g,p]),*run.stats.f1(truth[g],pred[p]))
                    values[i,j]=cache[g,p]
                raw.append(dict(point=POINTS[i],gt_id=j,group=groups[image],label=m['class_name'],
                          size=m['size_bin'],area=m['area640_px2'],short=m['short640_px'],fill=m['fill'],
                          detection=p,**dict(zip(('hit','iou','bf1_r1','bf1_r2'),values[i,j].tolist()))))
    require(len(raw)==4*296 and np.isfinite(values).all(),'GT coverage')
    stem=f'{task}_{epoch:03d}'
    c.csv_out(private/(stem+'_gt.csv'),raw)
    c.csv_out(private/(stem+'_folds.csv'),folds)
    full={k:dict(threshold=cuts[i],**counts(int(values[i,:,0].sum()),int(fp[i]),296)) for i,k in enumerate(POINTS)}
    require(all(held['fixed'][k]==full['fixed'][k] for k in ('tp','fp','fn')),'fixed fold parity')
    consistent=all(native['mask_'+k]==full['fixed'][k] for k in ('tp','fp','fn'))
    return values,dict(full=full,held=held,fixed_matches=consistent,
           native_fixed={k:native['mask_'+k] for k in ('tp','fp','fn','precision','recall')},
           gt_digest=sha256(private/(stem+'_gt.csv')),fold_digest=sha256(private/(stem+'_folds.csv')))


def changes(a,b,strata):
    result=[]
    for i,point in enumerate(POINTS):
        for name,ids in strata.items():
            x,y=a[i,ids],b[i,ids]
            both=(x[:,0]*y[:,0]).astype(bool)
            result.append(dict(point=point,stratum=name,gt=len(ids),common=int(both.sum()),
                gained=int((x[:,0]>y[:,0]).sum()),lost=int((x[:,0]<y[:,0]).sum()),
                missed=int(((x[:,0]+y[:,0])==0).sum()),
                common_delta=(x[both,1:]-y[both,1:]).mean(0).tolist() if both.any() else None,
                zero_miss_delta=(x[:,1:]-y[:,1:]).mean(0).tolist()))
    return result


def main():
    table=c.load_gt_rows(DIST/'val_gt_instance_audit.csv')
    geom,strata=geometry(table)
    strata['all']=list(range(296))
    roster=[geom[k] for k in table[3]]
    for f in ('class_name','size_bin'):
        for v in sorted({r[f] for r in roster}):
            strata[v]=[i for i,r in enumerate(roster) if r[f]==v]
    require(sha256(DEST/'folds.json')==c.read(OUT/'FOLDS.json')['folds_sha256'],'frozen folds')
    plan=c.read(DEST/'folds.json')
    (OUT/'points').mkdir(exist_ok=True)
    private=DEST/'workpoints02'
    private.mkdir(exist_ok=True)
    arrays={}
    for t in TASKS:
        for row in c.read(OUT/(t+'.json'))['master']:
            e=row['epoch']
            if not (row['best'] or row['last']):
                continue
            x,report=endpoint(t,e,P7/t,table,plan,geom,private)
            save(OUT/'points'/f'{t}_{e:03}.json',report)
            for key in ('best','last'):
                if row[key]:
                    arrays[t,key]=x
            print(t,e,report['fixed_matches'],flush=True)
    for t,control in [('F01','B02'),('F02','F01'),('F03','R01'),('F04','F03')]:
        for key in ('best','last'):
            rows=changes(arrays[t,key],arrays[control,key],strata)
            save(OUT/'points'/f'{t}_minus_{control}_{key}.json',dict(order=['iou','bf1_r1','bf1_r2'],rows=rows))


if __name__=='__main__':
    main()
