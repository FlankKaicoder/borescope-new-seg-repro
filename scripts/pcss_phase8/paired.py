"""Offline, phase-qualified paired estimands. No model runtime or seeding from performance."""
from pathlib import Path
import os
import csv
import io
import json
import sys
from statistics import mean
import numpy as np

from tools.exp18.common import require,sha256,digest
from .decision import OUT,summarize,paired,read
from .evaluate import c,save,run
from .contrast import DIST,DEST,POINTS,geometry,endpoint,changes
from .policy import ARMS,arm_id
from .cache import budget
from scripts.pcss_phase6b.p00.archive import save_once

BASE=Path(os.environ['P8_ARCH'])
ROOT=OUT/'paired'
METRICS=('best','last','tail','no_tip')


def csv_write(path,rows):
    require(rows and path.is_absolute(),'nonempty artifact')
    buf=io.StringIO()
    out=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    val=buf.getvalue().encode('utf-8-sig')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(path.read_bytes()==val,'frozen CSV drift '+path.name)
    else:
        save_once(path,val)


def csv_read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def roster():
    p=OUT/'INITIALIZATION_DECISION.json'
    if not p.exists():
        return {}
    name=read(p)['selected']
    d=('P7-B02','P7-R01')
    a=('P8-A01','P8-A02')
    require(name in ('COCO','DINO'),'J0')
    j=d if name=='DINO' else a
    b=('P8-B01','P8-B02')
    box=('P8-C01','P8-C02')
    return dict(K1=(d,a),K2=(('P7-F01','P7-F03'),('P8-A03','P8-A04')),
                K3=(b,j),K4=(box,j),K5=(b,box))


def directory(name):
    era,t=name.split('-')
    if era=='P7':
        require(t in ('F01','F03','B02','R01') and read(OUT/'evaluation'/(t+'.json'))['status']=='PASS_H4_AP','P7')
        return DEST/t
    require(era=='P8' and t in ARMS,'P8')
    stats=BASE/'formal'/t/'evaluation'
    proof=read(OUT/t/'formal/REPLAY.json')
    require(proof['status']=='PASS_G8' and sha256(stats/'aps.csv')==proof['aps'],'P8 AP')
    return stats


def calculate_points(t):
    name='P8-'+t
    ap=summarize(directory(name)/'aps.csv')
    require(sha256(DEST/'folds.json')==read(OUT/'evaluation/FOLDS.json')['folds_sha256'],'fold identity')
    table=c.load_gt_rows(DIST/'val_gt_instance_audit.csv')
    geom,_=geometry(table)
    plan=read(DEST/'folds.json')
    base=BASE/'formal'/t
    arm=read(OUT/t/'formal/ARCHIVE.json')
    source=BASE/'packages'/arm['job']/'restored'/arm_id(t)
    public=OUT/t/'formal'
    for e in sorted({ap['best_epoch'],max(ap['trace'])}):
        p=public/f'POINTS_{e:03}.json'
        if not p.exists():
            stage=next(base/f'points{e:03}_{i}' for i in range(1,5) if not (base/f'points{e:03}_{i}').exists())
            stage.mkdir()
            _,result=endpoint(t,e,base,table,plan,geom,stage,source=source)
            save(p,dict(**result,private=stage.name,epoch=e,aps=ap['pin']))
        print('WORKPOINT',name,e,read(p)['fixed_matches'],flush=True)


def point(name,e):
    era,t=name.split('-')
    if era=='P7':
        result=read(OUT/'evaluation/points'/f'{t}_{e:03}.json')
        base=DEST/'workpoints02'
    else:
        result=read(OUT/t/'formal'/f'POINTS_{e:03}.json')
        base=BASE/'formal'/t/result['private']
        require(result['aps']==sha256(directory(name)/'aps.csv'),'point identity')
    stem=f'{t}_{e:03}'
    path=base/(stem+'_gt.csv')
    require(sha256(path)==result['gt_digest'] and sha256(base/(stem+'_folds.csv'))==result['fold_digest'],'GT pin')
    gt=np.full((4,296,4),np.nan)
    for row in csv_read(path):
        gt[POINTS.index(row['point']),int(row['gt_id'])]=[float(row[k]) for k in ('hit','iou','bf1_r1','bf1_r2')]
    require(np.isfinite(gt).all(),'GT coverage')
    return result,gt


def matrix(name,e,ap):
    p=directory(name)/f"{name.split('-')[1]}_MASTER_{e:03}_group.npy"
    v=np.load(p,allow_pickle=False)
    require(v.shape==(2090,2,9,3) and abs(v[0,0,0,0]-ap['trace'][e])<=1.e-12 and
            np.isfinite(v[1:2001,0,:2,0]).sum(0).tolist()==[1740,1995],'paired resampling')
    return v


def grouped(k,span,arrays):
    require(len(arrays)==2 and np.array_equal(np.isfinite(arrays[0]),np.isfinite(arrays[1])),'shared group draws')
    a=100*(arrays[0]+arrays[1])/2
    out=[]
    for i,domain in enumerate(run.stats.DOMAINS):
        for j,label in enumerate(run.stats.LABELS):
            for l,measure in enumerate(('AP50_95','AP50','AP75')):
                v=a[:,i,j,l]
                boot=v[1:2001]
                loo=v[2001:]
                boot=boot[np.isfinite(boot)]
                loo=loo[np.isfinite(loo)]
                lo,hi=np.quantile(boot,[.025,.975])
                out.append(dict(contrast=k,endpoint=span,domain=domain,label=label,metric=measure,
                    observed_pp=v[0],valid=len(boot),low_pp=lo,high_pp=hi,positive=float((boot>0).mean()),
                    loo_valid=len(loo),loo_min_pp=loo.min(),loo_max_pp=loo.max(),
                    loo_sign_changes=int((loo*v[0]<0).sum())))
    return out


def strata():
    table=c.load_gt_rows(DIST/'val_gt_instance_audit.csv')
    geometry_map,groups=geometry(table)
    groups['all']=list(range(296))
    for key in ('class_name','size_bin'):
        v=[geometry_map[k][key] for k in table[3]]
        for x in sorted(set(v)):
            groups[x]=[i for i,s in enumerate(v) if s==x]
    return groups

def flat_changes(head,x,y,groups,fixed):
    for item in changes(x,y,groups):
        a=item.pop('common_delta') or [None]*3
        b=item.pop('zero_miss_delta')
        row=dict(**head,**item,source='retained_standard',
                 fixed_parity=fixed if item['point']=='fixed' else None)
        for i,k in enumerate(('mask_iou','bf1_r1','bf1_r2')):
            row[k+'_common']=a[i]
            row[k+'_all']=b[i]
        yield row


def contrast(k,arms):
    delta={}
    matrices={'best':[],'last':[]}
    movement,points,classes=[],[],[]
    groups=strata()
    for seed,x,y in zip((42,142),*arms,strict=True):
        paths=[directory(t)/'aps.csv' for t in (x,y)]
        a,b=map(summarize,paths)
        delta[seed]=paired(a,b)
        head=dict(contrast=k,seed=seed,candidate=x,control=y)
        for span in matrices:
            key=dict(head,endpoint=span)
            e,f=[v['best_epoch'] if span=='best' else max(v['trace']) for v in (a,b)]
            matrices[span].append(matrix(x,e,a)-matrix(y,f,b))
            first,u=point(x,e)
            second,v=point(y,f)
            fixed=first['fixed_matches'] and second['fixed_matches']
            movement.extend(flat_changes(key,u,v,groups,fixed))
            for name,epoch,d in ((x,e,first),(y,f,second)):
                for kind in ('full','held'):
                    for p in POINTS:
                        measure=d[kind][p]
                        values=measure if kind!='full' or p!='fixed' else d['native_fixed']
                        points.append(dict(**key,method=name,epoch=epoch,point=p,setting=kind,
                                           threshold=measure.get('threshold'),fixed_parity=d['fixed_matches'],
                                           **{r:values[r] for r in ('tp','fp','fn','precision','recall')}))
            def ap_rows(p,epoch):
                rows=[r for r in csv_read(p) if int(r['epoch'])==epoch and r['role']=='MASTER']
                require(len(rows)==18 and all(int(r['seed'])==seed for r in rows),'matched seed')
                return {(r['domain'],r['label']):r for r in rows}
            ra,rb=ap_rows(paths[0],e),ap_rows(paths[1],f)
            for t in sorted(ra):
                classes.append(dict(**key,domain=t[0],label=t[1],
                    **{metric+'_pp':100*(float(ra[t][metric])-float(rb[t][metric])) for metric in ra[t]
                       if metric.startswith('ap')}))
    avg={m:mean(d[m] for d in delta.values()) for m in METRICS}
    support=all(d['best']>0 for d in delta.values()) and avg['best']>=.5 and (
             avg['last']>0 or avg['tail']>0) and avg['no_tip']>=0
    stats=[row for span,arrays in matrices.items() for row in grouped(k,span,arrays)]
    require(abs(stats[0]['observed_pp']-avg['best'])<=1.e-10,'group arithmetic')
    if k=='K1':
        require(avg==read(OUT/'INITIALIZATION_DECISION.json')['mean_pp'],'K1 decision drift')
    dest=ROOT/k
    outputs={}
    for name,rows in [('gt',movement),('points',points),('classes',classes),('groups',stats)]:
        path=dest/(name+'.csv')
        csv_write(path,rows)
        outputs[name]=sha256(path)
    result=dict(contrast=k,arms=[list(a) for a in arms],paired_pp={str(s):row for s,row in delta.items()},
                mean_pp=avg,quantitative_screen=support if k in ('K3','K5') else None,files=outputs)
    save(dest/'SUMMARY.json',result)
    print(k,avg,flush=True)
    return result


def main(*tasks):
    budget(BASE,2**30)
    for task in tasks:
        calculate_points(task)
    complete={}
    for k,arms in roster().items():
        if all((OUT/t[3:]/'formal/REPLAY.json').exists() for side in arms for t in side if t.startswith('P8-')):
            complete[k]=contrast(k,arms)
    if {'K3','K4','K5'}<=complete.keys():
        for s in ('42','142'):
            for m in METRICS:
                a,b,c=(complete[k]['paired_pp'][s][m] for k in ('K3','K4','K5'))
                require(abs(a-b-c)<=1.e-12,'geometry identity')
        save(ROOT/'IDENTITY.json',dict(status='PASS',tolerance_pp=1.e-12,
              evidence={k:sha256(ROOT/k/'SUMMARY.json') for k in ('K3','K4','K5')}))


if __name__=='__main__':
    main(*sys.argv[1:])
