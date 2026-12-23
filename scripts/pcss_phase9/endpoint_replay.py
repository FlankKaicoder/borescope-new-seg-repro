"""Endpoint replay on Windows after full study closure. Reuse the Phase 8 bootstrap unchanged."""
import hashlib
import numpy as np
from scripts.pcss_phase7.a04 import bootstrap, stats
from scripts.pcss_phase6b.analysis import common
from .policy import PIN, PLAN, private, require, sha256, digest, seal, read
from .sampling import design
from .study_index import CompletedStudy, SEEDS, METHODS, CONTRASTS, PUBLIC, csv_once, read_csv, paired_effects

DATA_KEYS=('conf','target_cls','gt_ordinals','pred_cls','tp','tp_m','box_iou','mask_iou','gt_area')
FOCUS={'tiny_burn':('Burn','tiny'),'tiny_dent':('Dent','tiny'),'large_corrosion':('corrosion','large')}


def watch_order(data,order,reference):
    n=len(reference)
    require(order.dtype.kind in 'iu' and order.shape==(n,) and np.array_equal(np.sort(order),np.arange(n))
            and np.array_equal(reference,data['conf']) and np.isfinite(reference).all()
            and np.all(np.diff(reference[order])<=0),'original confidence permutation')


def flatten(records,order):
    data={k:np.concatenate([r[k] for r in records.values()]) for k in ('tp_m','tp','pred_cls','target_cls','conf')}
    data.update(images=np.array(list(records)),n_gt=np.array([len(r['target_cls']) for r in records.values()]),
                n_pred=np.array([len(r['pred_cls']) for r in records.values()]),order=order)
    return data


def replay(evaluation,table):
    records={}
    with np.load(evaluation.prediction,allow_pickle=False) as z:
        for i in range(154):
            prefix=f'{i:03}_'
            image=str(z[prefix+'image_id'])
            require(image not in records,'duplicate image')
            records[image]={k:z[prefix+k] for k in DATA_KEYS}
        order=z['order']
        values=flatten(records,order)
        watch_order(values,order,z['native_conf'])
        common.gt_check(records,table)
        for d in stats.DOMAINS:
            ap=common.check_ap(list(records.values()),evaluation.summary,d,order=order)
            require(np.allclose(ap,z['ap_'+d],atol=1e-12,rtol=0),'7x10 AP replay')
    return records,values


def fixed(records,table,summary):
    counts,keys=common.hit_stats(records,PLAN['val']['conf'])
    frozen=summary['fixed_counts']
    require(all(counts[k]==frozen['overall'][k] for k in ('gt','detections','mask_tp','mask_fp','mask_fn',
                                                         'box_tp','box_fp','box_fn')),'operating point mismatch')
    gt,groups,sizes,roster=table
    flags=np.array([int(k in keys) for k in roster])
    fp=np.array([counts[i] for i in range(7)])
    for i,c in enumerate(frozen['per_class']):
        require(c['mask_fp']==fp[i] and c['mask_tp']==sum(key in keys for key in roster if gt[key[0]][key[1]]==i),
                'working point class association')
    return flags,fp


def strata(table):
    gt,_,sizes,keys=table
    result={'all':list(range(len(keys)))}
    for name in common.LABELS:
        result['class_'+name]=common.membership(table,name,'all')
    for size in sorted(set(sizes.values())):
        result['size_'+size]=common.membership(table,'all',size)
        for name in common.LABELS:
            cells=common.membership(table,name,size)
            if cells:
                result['class_size_'+name+'_'+size]=cells
    for name,(label,size) in FOCUS.items():
        result[name]=common.membership(table,label,size)
    require(all(result.values()) and len(result['tiny_burn'])==31 and len(result['large_corrosion'])==19,
            'phase 8 geometry roster')
    return result


def check_matrix(array,valid,score):
    require(array.shape==(2090,2,9,3) and abs(array[0,0,0,0]-score)<1.e-12 and
            all(np.array_equal(np.isfinite(array[:,domain,:2,k]),valid) for domain in range(2)
                for k in range(3)),'bootstrap shape, eligibility or anchor mismatch')


def cache_matrix(study,ev,values,table,valid):
    root=private()/'analysis/groups'/study.pin
    root.mkdir(parents=True,exist_ok=True)
    stem=root/f'{ev.method}_{ev.seed}_{ev.epoch:03}'
    path=stem.with_suffix('.npy')
    marker=stem.with_suffix('.json')
    identity=dict(approval=study.pin,source=ev.receipt,prediction=sha256(ev.prediction),
                  bootstrap=sha256(bootstrap.__file__),plan=PLAN['val']['grid'])
    if marker.exists():
        require(read(marker)==dict(**identity,array=sha256(path)),'stale sample cache')
        matrix=np.load(path,allow_pickle=False)
    else:
        matrix=bootstrap.resample(*bootstrap.prepare(values,table))
        check_matrix(matrix,valid,ev.summary['mask_map'])
        if not path.exists():
            with path.open('xb') as f:
                np.save(f,matrix,allow_pickle=False)
        require(np.array_equal(matrix,np.load(path,allow_pickle=False),equal_nan=True),'group cache integrity')
        seal(marker,dict(**identity,array=sha256(path)))
    check_matrix(matrix,valid,ev.summary['mask_map'])
    return matrix,sha256(marker)


def grouped(delta):
    result=[]
    for d,domain in enumerate(stats.DOMAINS):
        for j,label in enumerate(stats.LABELS):
            for l,metric in enumerate(bootstrap.MEASURES):
                all_points=100*delta[:,d,j,l]
                center=all_points[0]
                draws=all_points[1:2001]
                loo=all_points[2001:]
                boot=draws[np.isfinite(draws)]
                keep=loo[np.isfinite(loo)]
                require(np.isfinite(center) and len(boot) and len(keep),'missing paired contrast')
                lo,hi=np.quantile(boot,[.025,.975])
                extreme=np.nanargmax(np.abs(loo-center))
                result.append(dict(domain=domain,label=label,metric=metric,observed_pp=center,draws=2000,
                    valid=len(boot),low_pp=lo,high_pp=hi,positive=float(np.mean(boot>0)),
                    loo_valid=len(keep),loo_min_pp=keep.min(),loo_max_pp=keep.max(),
                    loo_sign_changes=int(np.sum(keep*center<0)),max_loo_shift_pp=abs(loo[extreme]-center),
                    max_loo_index=int(extreme)))
    return result


def summarize_groups(arrays,head,groups,omit):
    contrasts=paired_effects(arrays)
    for key in CONTRASTS:
        a,b=(contrasts[key,seed] for seed in SEEDS)
        require(np.array_equal(np.isfinite(a),np.isfinite(b)),'group draws differ by seed')
        for seed,x in ((42,a),(142,b),('mean',(a+b)*.5)):
            prefix=dict(**head,key=key,seed=seed)
            groups.extend(dict(**prefix,**row) for row in grouped(x))
            for i,row in enumerate(x[2001:]):
                omit.append(dict(**prefix,group_index=i,mask_pp=100*row[0,0,0],macro6_pp=100*row[0,1,0],
                                 box_pp=100*row[1,0,0]))


def selection(study):
    meta=read(PUBLIC/'METRICS.json')
    require(study.pin==meta['unblind'] and all(sha256(PUBLIC/(k+'.csv'))==pin for k,pin in meta['files'].items()),
            'tabulated sources')
    rows=read_csv(PUBLIC/'endpoints.csv')
    selected={(r['method'],int(r['seed']),r['span']):r for r in rows if r['role']=='MASTER' and r['span']!='tail6'}
    require(len(selected)==28,'endpoints')
    return selected


def endpoints(study):
    table,ids,_,valid,sampling=design()
    chosen=selection(study)
    cells=strata(table)
    index,points,scales,groups,omit,changes=[],[],[],[],[],[]
    for span in ('best','last'):
        matrices={}
        flags={}
        for m in METHODS:
            for seed in SEEDS:
                selected=chosen[m,seed,span]
                epoch=int(selected['epochs'])
                head=dict(method=m,seed=seed,span=span,epoch=epoch)
                ev=study.evaluation(m,seed,epoch)
                require(ev.summary['mask_map']==float(selected['mask_ap50_95']),'selection identity')
                records,values=replay(ev,table)
                matrices[m,seed],pin=cache_matrix(study,ev,values,table,valid)
                standard_hits,standard_fp=fixed(records,table,ev.summary)
                if m=='legacy':
                    hits,fp=standard_hits,standard_fp
                    origin='STANDARD_postfilter'
                else:
                    fix=study.evaluation(m,seed,epoch,mode='FIXED')
                    direct,_=replay(fix,table)
                    hits,fp=fixed(direct,table,fix.summary)
                    origin='FIXED'
                flags[m,seed]=hits.astype(float)
                parity=(int(hits.sum())==int(selected['mask_tp']) and int(fp.sum())==int(selected['mask_fp']))
                require(m=='legacy' or parity,'fixed table replay')
                index.append(dict(**head,receipt=ev.receipt,prediction=sha256(ev.prediction),samples=pin,
                                  rank=hashlib.sha256(values['order'].tobytes()).hexdigest()))
                points.append(dict(**head,origin=origin,recorded_tp=int(selected['mask_tp']),
                         recorded_fp=int(selected['mask_fp']),recorded_fn=int(selected['mask_fn']),
                         replay_tp=int(hits.sum()),replay_fp=int(fp.sum()),recorded_parity=parity,
                         standard_same_hits=bool(np.array_equal(hits,standard_hits)),
                         standard_same_fp_by_class=bool(np.array_equal(fp,standard_fp))))
                for name,positions in cells.items():
                    tp=int(hits[positions].sum())
                    scales.append(dict(**head,origin=origin,stratum=name,gt=len(positions),tp=tp,
                                       fn=len(positions)-tp,recall=tp/len(positions)))
                print('VERIFIED',m,seed,span,flush=True)
        summarize_groups(matrices,dict(span=span),groups,omit)
        delta=paired_effects(flags)
        for k,terms in CONTRASTS.items():
            for s in (*SEEDS,'mean'):
                row=delta[k,s] if s!='mean' else (delta[k,42]+delta[k,142])*.5
                for name,positions in cells.items():
                    x=row[positions]
                    gains=losses=None
                    if len(terms)==2:
                        vectors=[delta[k,seed][positions] for seed in (SEEDS if s=='mean' else (s,))]
                        gains=float(np.mean([sum(v>0) for v in vectors]))
                        losses=float(np.mean([sum(v<0) for v in vectors]))
                    changes.append(dict(key=k,span=span,seed=s,stratum=name,gt=len(x),gained=gains,lost=losses,
                                        net_hits=x.sum(),recall_pp=100*x.mean()))
    tables=dict(captures=index,working_points=points,scale_recall=scales,paired_recall=changes,
                source_groups=groups,leave_one_out=omit)
    pins={name:csv_once(PUBLIC/(name+'.csv'),rows) for name,rows in tables.items()}
    return seal(PUBLIC/'REPLAY.json',dict(protocol=PIN,unblind=study.pin,sampling=sampling,
                master_endpoints=len(index),unique_predictions=len(set(r['prediction'] for r in index)),files=pins,
                group_id='ordinal in sorted frozen VAL group digests',scope='MASTER Best and E200'))


if __name__=='__main__':
    print(endpoints(CompletedStudy()))
