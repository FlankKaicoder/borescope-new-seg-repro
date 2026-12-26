"""Derived descriptive tables from sealed, selected endpoints. No new model selection."""
from statistics import mean,pstdev
from .policy import OUT,read,sha256,seal,require
from .study_index import CompletedStudy,PUBLIC,SEEDS,METHODS,EPOCHS,CONTRASTS,read_csv,csv_once,grade,joint_best
from .tabulate import POINT_KEYS,SCORE


def report(study):
    for name in ('METRICS','REPLAY','TRAINING'):
        rec=read(PUBLIC/(name+'.json'))
        base=PUBLIC/'training' if name=='TRAINING' else PUBLIC
        require(study.pin==rec['unblind'] and all(sha256(base/(k+'.csv'))==v for k,v in rec['files'].items()),
                'input seal '+name)
    def rows(name):
        return read_csv(PUBLIC/(name+'.csv'))
    def avg(rr,k):
        return mean(float(r[k]) for r in rr)
    trace={(r['method'],int(r['seed']),r['role'],int(r['epoch'])):r for r in rows('epochs') if r['mode']=='STANDARD'}
    ends={(r['method'],int(r['seed']),r['role'],r['span']):r for r in rows('endpoints')}
    summary={(r['method'],r['role'],r['span']):r for r in rows('means')}
    group={(r['key'],r['label'],r['span']):r for r in rows('source_groups')
           if r['metric']=='AP50_95' and r['domain']=='mask' and r['seed']=='mean'}
    changes={(r['key'],r['span'],r['stratum']):r for r in rows('paired_recall') if r['seed']=='mean'}
    periods=[]
    labels=read(OUT/'engineering/SAMPLING.json')['class_order']
    classes=[]
    fixed=rows('working_points')
    require(len(fixed)==28 and all(r['recorded_parity']=='True' for r in fixed),'working point replay')
    for m in METHODS:
        for s in SEEDS:
            for role in ('MASTER','EMA'):
                epoch=joint_best({e:[float(trace[m,s,role,e][k]) for k in ('box_ap50_95',SCORE)] for e in EPOCHS})
                require(epoch==int(ends[m,s,role,'best']['epochs']),'selection')
                for start,stop in [(5,50),(55,100),(105,150),(155,200),(175,200)]:
                    vals=[100*float(trace[m,s,role,e][SCORE]) for e in EPOCHS if start<=e<=stop]
                    periods.append(dict(method=m,seed=s,role=role,from_epoch=start,to_epoch=stop,n=len(vals),
                                        mean_pct=mean(vals),min_pct=min(vals),max_pct=max(vals),sd_pp=pstdev(vals)))
            for span in ('best','last'):
                ep=ends[m,s,'MASTER',span]
                e=int(ep['epochs'])
                std=study.evaluation(m,s,e)
                point=std if m=='legacy' else study.evaluation(m,s,e,mode='FIXED')
                cls=std.summary['per_class']
                counts=point.summary['fixed_counts']['per_class']
                require(all(abs(mean(v[k] for v in cls)-float(ep[k]))<1.e-12
                            for k in ('mask_ap50_95','mask_ap50','box_ap50_95','box_ap50')) and
                        all(sum(v[k] for v in counts)==int(ep[k]) for k in POINT_KEYS),'class aggregate')
                for a,b in zip(cls,counts,strict=True):
                    i=a['id']
                    require(b['id']==i and a['class']==b['class']==labels[i],'class map')
                    classes.append(dict(method=m,seed=s,epoch=e,span=span,label=labels[i],
                             mask_ap50=a['mask_ap50'],mask_ap50_95=a['mask_ap50_95'],box_ap50=a['box_ap50'],
                             box_ap50_95=a['box_ap50_95'],mask_precision=a['mask_precision'],mask_recall=a['mask_recall'],
                             point_source='STANDARD_postfilter' if m=='legacy' else 'FIXED',**{k:b[k] for k in POINT_KEYS}))
    for (m,role,span),r in summary.items():
        selected=[ends[m,s,role,span] for s in SEEDS]
        require(all(abs(avg(selected,k)-float(r[k]))<1e-12 for k in r if k not in ('method','role','span')),
                'rounded or unmatched mean')
    review=[]
    for t in rows('tiers'):
        if t['role']!='MASTER':
            continue
        k=t['key']
        def paired(s,span,field=SCORE):
            return sum(sign*float(ends[m,s,'MASTER',span][field]) for m,sign in CONTRASTS[k])*(1 if field in POINT_KEYS else 100)
        seed=[paired(s,'best') for s in SEEDS]
        expected=[mean(paired(s,span,field) for s in SEEDS) for span,field in
                  (('best',SCORE),('last',SCORE),('tail6',SCORE),('best','macro6_mask_ap50_95'))]
        require(all(abs(float(t[name])-v)<1.e-10 for name,v in zip(('best_pp','last_pp','tail6_pp','macro6_pp'),
                    expected,strict=True)) and t['grade']==grade(k,seed,*expected[1:]),'endpoint audit')
        best=group[k,'macro7','best']
        last=group[k,'macro7','last']
        without=group[k,'macro6_without_tip','best']
        require(abs(expected[0]-float(best['observed_pp']))<1.e-8 and abs(expected[1]-float(last['observed_pp']))<1.e-8
                and abs(expected[3]-float(without['observed_pp']))<1.e-8,'original order AP replay')
        for c in labels:
            contrast=sum(sign*mean(100*r[SCORE] for r in classes if r['method']==m and r['span']=='best' and
                        r['label']==c) for m,sign in CONTRASTS[k])
            require(abs(contrast-float(group[k,c,'best']['observed_pp']))<1e-8,'class replay '+c)
        review.append(dict(**t,interval_low=best['low_pp'],interval_high=best['high_pp'],
            interval_includes_zero=float(best['low_pp'])<=0<=float(best['high_pp']),
            loo_sign_changes=best['loo_sign_changes'],loo_without_tip_sign_changes=without['loo_sign_changes'],
            negative_class_changes='|'.join(c for c in labels if float(group[k,c,'best']['observed_pp'])<0),
            **{n+'_recall_pp':changes[k,'best',n]['recall_pp'] for n in ('tiny_burn','tiny_dent','large_corrosion')}))
    require(len(review)==11 and len(classes)==196 and len(periods)==140,'full supplementary tables')
    book={'endpoint_classes':classes,'study_flags':review,'stages':periods}
    return seal(PUBLIC/'SUMMARY.json',dict(unblind=study.pin,
                files={k:csv_once(PUBLIC/(k+'.csv'),r) for k,r in book.items()}))


if __name__=='__main__':
    print(report(CompletedStudy()))
