"""Tabulate signed receipts after study closure. No inference and no checkpoint writes."""
from statistics import mean
import math
from .policy import PLAN, MATRIX, PIN, OUT, private, require, sha256, read, seal, digest
from .study_index import (CompletedStudy, EPOCHS, SEEDS, METHODS, CONTRASTS, PUBLIC, csv_once,
                          joint_best, candidates, grade, paired_effects)
from .sampling import design

ROLES=PLAN['val']['roles']
MODES=PLAN['val']['modes']
TAIL=PLAN['val']['tail6']
DOMAINS=('box','mask')
METRICS=('ap50','ap50_95','precision','recall')
POINT_KEYS=('gt','detections','box_tp','box_fp','box_fn','mask_tp','mask_fp','mask_fn')
SCORE='mask_ap50_95'
SPAN_ORDER=('best','last','tail6')
EXTRA=('macro6','weighted')
DELTA=(SCORE,'mask_ap50','box_ap50_95','box_ap50','macro6_mask_ap50_95','weighted_mask_ap50_95',
       'mask_precision','mask_recall','box_precision','box_recall','mask_tp','mask_fp','mask_fn')


def aggregate(classes,overall,support):
    require([row['id'] for row in classes]==list(range(7)) and
            [row['support'] for row in classes]==support and sum(support)==296,'class roster')
    result={}
    for d in DOMAINS:
        for metric in METRICS:
            key=d+'_'+metric
            values=[r[key] for r in classes]
            value=overall[d+'_'+{'ap50':'map50','ap50_95':'map'}.get(metric,metric)]
            require(all(0.<=v<=1. for v in (*values,value)) and abs(mean(values)-value)<=1e-12,
                    'class reduction '+key)
            result[key]=value
            if metric.startswith('ap'):
                result['macro6_'+key]=mean(v for i,v in enumerate(values) if i!=5)
                result['weighted_'+key]=sum(v*n for v,n in zip(values,support,strict=True))/sum(support)
    return result


def counts(row):
    vals={k:int(row[k]) for k in POINT_KEYS}
    for d in DOMAINS:
        tp=vals[d+'_tp']
        require(min(vals[k] for k in POINT_KEYS)>=0 and tp+vals[d+'_fn']==vals['gt'] and
                tp+vals[d+'_fp']==vals['detections'],'fixed counts')
        vals['fixed_'+d+'_precision']=tp/vals['detections'] if vals['detections'] else None
        vals['fixed_'+d+'_recall']=tp/vals['gt'] if vals['gt'] else None
    return vals


def reduce_one(ev,support,labels):
    head=dict(method=ev.method,seed=ev.seed,epoch=ev.epoch,role=ev.role,mode=ev.mode)
    data=ev.summary
    per=data['per_class']
    group=aggregate(per,data,support)
    fixed=data['fixed_counts']
    overall=counts(fixed['overall'])
    details=[]
    for i,(r,f) in enumerate(zip(per,fixed['per_class'],strict=True)):
        require(f['id']==i and labels[i]==f['class']==r['class'] and f['gt']==support[i],'class association')
        details.append(dict(**head,class_id=i,label=labels[i],
                            **{d+'_'+k:r[d+'_'+k] for d in DOMAINS for k in METRICS},**counts(f)))
    require(all(sum(row[k] for row in details)==overall[k] for k in POINT_KEYS),'fixed total')
    return dict(**head,**group,**overall,checkpoint=ev.state,receipt=ev.receipt),details


def historical(study,seed,e,role,mode):
    r=study.history[seed,e,role,mode]
    values={d+'_'+k:float(r['native_'+d+'_'+k]) for d in DOMAINS for k in METRICS}
    for prefix,col in [('macro6','macro6_without_tip_curl'),('weighted','support_weighted')]:
        for d in DOMAINS:
            for k in ('ap50','ap50_95'):
                values[prefix+'_'+d+'_'+k]=float(r[col+'_'+d+'_'+k])
    return dict(method='legacy',seed=seed,epoch=e,role=role,mode=mode,**values,
                **counts({k:r['fixed_'+k] for k in POINT_KEYS}),checkpoint=r['checkpoint_sha256'],
                receipt=r['val_receipt_sha256'])


def endpoint_rows(table,role):
    result={}
    for m in METHODS:
        for seed in SEEDS:
            std={e:table[m,seed,e,role,'STANDARD'] for e in EPOCHS}
            best=joint_best({e:(row['box_ap50_95'],row[SCORE]) for e,row in std.items()})
            if m=='legacy' and role=='MASTER':
                require(set([best,200])=={e for s,e in PLAN['historic_val'] if s==seed},'bridge scope')
            for span,epochs in [('best',[best]),('last',[200]),('tail6',TAIL)]:
                rows=[std[e] for e in epochs]
                fixed=[table[m,seed,e,role,'FIXED'] for e in epochs]
                require(all(a['checkpoint']==b['checkpoint'] for a,b in zip(rows,fixed,strict=True)),
                        'working point must match Standard checkpoint')
                values={}
                for k in rows[0]:
                    if k in ('method','seed','epoch','role','mode','checkpoint','receipt'):
                        continue
                    source=fixed if k in POINT_KEYS or k.startswith('fixed_') else rows
                    values[k]=mean(r[k] for r in source) if all(r[k] is not None for r in source) else None
                result[m,seed,span]=dict(method=m,seed=seed,role=role,span=span,epochs='|'.join(map(str,epochs)),
                                         points=len(epochs),**values)
    return result


def contrasts(summary):
    data={}
    for span in SPAN_ORDER:
        for field in DELTA:
            values={(m,s):summary[m,s,span][field] for m in METHODS for s in SEEDS}
            scale=1 if field in POINT_KEYS else 100
            for key,v in paired_effects(values).items():
                data.setdefault((*key,span),{})[field]=scale*v
    diffs=[]
    totals=[]
    for k,terms in CONTRASTS.items():
        label=MATRIX['contrasts'][int(k[1:])]
        for span in SPAN_ORDER:
            for seed in (*SEEDS,'mean'):
                changes={f:mean(data[k,s,span][f] for s in SEEDS) for f in DELTA} if seed=='mean' else data[k,seed,span]
                diffs.append(dict(key=k,contrast=label,seed=seed,span=span,**changes))
        pair=[data[k,s,'best'][SCORE] for s in SEEDS]
        def avg(span,field=SCORE):
            return mean(data[k,s,span][field] for s in SEEDS)
        best,last,tail=[avg(span) for span in SPAN_ORDER]
        macro6=avg('best','macro6_mask_ap50_95')
        totals.append(dict(key=k,contrast=label,seed42_pp=pair[0],seed142_pp=pair[1],best_pp=best,last_pp=last,
                           tail6_pp=tail,macro6_pp=macro6,grade=grade(k,pair,last,tail,macro6),
                           opposite_seeds=pair[0]*pair[1]<0,last_reversal=best*last<0,
                           tail_reversal=best*tail<0,macro6_reversal=best*macro6<0,
                           tp_change=avg('best','mask_tp'),fp_change=avg('best','mask_fp'),fn_change=avg('best','mask_fn')))
    return diffs,totals


def tabulate(study):
    _,_,_,_,sampling=design()
    support=sampling['support']
    labels=sampling['class_order']
    table={}
    cls=[]
    for m in METHODS:
        for s in SEEDS:
            for e in EPOCHS:
                checkpoints=set()
                for role in ROLES:
                    for mode in MODES:
                        key=(m,s,e,role,mode)
                        if m=='legacy':
                            r=historical(study,s,e,role,mode)
                        else:
                            r,details=reduce_one(study.evaluation(*key),support,labels)
                            cls.extend(details)
                        checkpoints.add(r['checkpoint'])
                        table[key]=r
                require(len(checkpoints)==1,'same saved epoch state')
            print('INDEXED',m,s,flush=True)
    require(len(table)==2240 and len(cls)==1920*7,'complete trace')
    spans=[]
    comparisons=[]
    summaries=[]
    for role in ROLES:
        role_rows=endpoint_rows(table,role)
        spans.extend(role_rows.values())
        diffs,summary=contrasts(role_rows)
        comparisons.extend(dict(role=role,**r) for r in diffs)
        summaries.extend(dict(role=role,**r) for r in summary)
    means=[]
    for m in METHODS:
        for role in ROLES:
            for span in SPAN_ORDER:
                rows=[r for r in spans if r['method']==m and r['role']==role and r['span']==span]
                require(len(rows)==2,'mean roster')
                av={k:mean(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
                    for k in rows[0] if k not in ('method','role','seed','span','epochs','points')}
                means.append(dict(method=m,role=role,span=span,**av))
    anchor={r['method']:100*r[SCORE] for r in means if r['role']=='MASTER' and r['span']=='best'
            and r['method'] in MATRIX['arms']}
    outputs={'epochs':table.values(),'classes':cls,'endpoints':spans,'means':means,
             'paired_changes':comparisons,'tiers':summaries}
    pins={k:csv_once(PUBLIC/(k+'.csv'),rows) for k,rows in outputs.items()}
    return seal(PUBLIC/'METRICS.json',dict(protocol=PIN,unblind=study.pin,files=pins,
                best_mean_pp=anchor,candidates=list(candidates(anchor)),native_jobs=1920,legacy_reference_rows=320,
                point_source='FIXED_at_same_epoch',ap_source='STANDARD',score_units='fraction',delta_units='pp_or_count'))


if __name__=='__main__':
    print(tabulate(CompletedStudy()))
