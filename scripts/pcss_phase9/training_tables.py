"""Post-closure tables. Input is the signed evidence, never a new training run or a new VJP."""
from collections import Counter, defaultdict
from statistics import mean, median
import math
from .study_index import CompletedStudy, PUBLIC, csv_once
from .policy import PIN, ARMS, CAL, PLAN, private, read, seal, require, sha256
from .calibration import ROUTES, decide, projections
from .integrity import rows
from .engineering_evidence import data_lines
from .queue import physical_counts
from .coordinator import cpu_count


def distribution(values):
    a=sorted(values)
    require(all(math.isfinite(v) for v in a),'invalid observation')
    def q(p):
        if not a:
            return None
        i=(len(a)-1)*p
        return a[int(i)]+(a[math.ceil(i)]-a[int(i)])*(i-int(i))
    return dict(n=len(a),p10=q(.1),median=q(.5),p90=q(.9),maximum=max(a,default=None))


def coeff(mode,weights):
    return weights[0 if mode in ('S0','S1') else 1]


def summarize(records,keys):
    grouped=defaultdict(list)
    for r in records:
        grouped[tuple(r[k] for k in keys)].append(r)
    for k,group in sorted(grouped.items()):
        active=[r for r in group if r['weighted'] is not None]
        cos=[r['cosine'] for r in active if r['cosine'] is not None]
        yield dict(zip(keys,k,strict=True),positions=len(group),**distribution(r['weighted'] for r in active),
                   mean_cosine=mean(cos) if cos else None,cosine_n=len(cos),opposing=sum(v<0 for v in cos))


def sparse(method,seed,row,weights):
    obs=row['observation']
    require(obs and row['step'] in PLAN['observations'] and obs['vjps']==1+sum(row['active']),'observation')
    for component in (*ROUTES[method],*(['joint'] if method in ('A0','SP') else [])):
        key='joint' if component=='joint' else ('S' if component.startswith('S') else 'P')
        lam=None if key=='joint' else coeff(component,weights)
        measure=obs['ratios'].get(component)
        active=all(row['active']) if key=='joint' else row['active'][int(key=='P')]
        require(active==(measure is not None),'sparse active state')
        for d in (*CAL['domains'][key],'native','neck'):
            raw=weighted=cosine=aux_norm=reference=None
            if measure is not None:
                raw=measure['ratio'].get(d)
                weighted=raw if key=='joint' else measure['weighted'].get(d)
                cosine=measure['cosine'].get(d)
                aux_norm=measure['aux'].get(d)
                reference=measure['y'].get(d)
                if key!='joint' and raw is not None:
                    require(math.isclose(weighted,raw*lam,rel_tol=1e-12),'changed lambda')
                if d in CAL['domains'][key]:
                    require(weighted is not None and reference>0,'missing ratio')
            yield dict(method=method,seed=seed,u=row['step'],epoch=row['epoch'],component=component,
                       domain=d,active=active,coefficient=lam,raw_ratio=raw if key!='joint' else None,
                       weighted=weighted,cosine=cosine,reference_norm=reference,component_norm=aux_norm,
                       applied_norm=aux_norm*(lam or 1.) if aux_norm is not None else None,
                       clip=row['clip'],update_norm=obs['movement'].get(d))


def trial_data(study,tables):
    def data(name):
        return read(study.file('calibrate',name+'.json'))
    frozen=data('FROZEN')
    choices={tuple(map(int,k.split('_'))):v['plan'] for k,v in frozen.items()}
    info=data('LAMBDA')
    initial=data('INITIAL')
    require(info['status']=='PASS' and info['trial'] in (0,1),'calibration status')
    for key in ('S','P','joint'):
        rule=initial[key]
        for variable,ceiling in (('R',CAL['regular_cap']),('Q',CAL['max_cap'])):
            limiting=rule[variable]
            bound=ceiling/limiting['value']
            tables['limiting_observations'].append(dict(family=key,statistic=variable,
                **{k:limiting[k] for k in ('seed','epoch','u','mode','domain','value','regular')},
                bound=bound,active_bound=bound==rule['cap'],joint_factor=initial['scale'],
                common_halvings=info['trial'],final_S=info['weights'][0],final_P=info['weights'][1]))
        for x in rule['observations']:
            factor=initial['scale'] if key=='joint' else rule['cap']*initial['scale']
            tables['gradient_calibration'].append(dict(family=key,**x,
                before_joint=x['value']*(1. if key=='joint' else rule['cap']),
                after_joint=x['value']*factor,weighted=x['value']*factor/(2**info['trial']),cosine=None))
    for (s,e),plan in sorted(choices.items()):
        eligible=data(f'eligibility_{s}_{e:03}/FROZEN')
        require(eligible['plan']==plan and len(eligible['population'])==21,'complete eligibility')
        for r in eligible['population']:
            u=r['u']
            tables['training_eligibility'].append(dict(seed=s,epoch=e,u=u,S0=r['S0'],S1=r['S1'],
                roi=r['roi'],slots=r['slots'],eligible=u in plan['intersection'],selected=u in plan['selected'],
                s_reg=u in plan['S']['regular'],s_stress=u==plan['S']['stress'],
                p_reg=u in plan['P']['regular'],p_stress=u==plan['P']['stress'],
                coverage_added=u in plan['cover'],coverage='|'.join(r['coverage'])))
    for trial in range(info['trial']+1):
        v=data(f'VIRTUAL_{trial}')
        records=v['records']
        require(initial==decide(choices,records) and v['decision']==projections(choices,records,trial),
                'calibration decision reproduction')
        for r in records:
            pos=dict(trial=trial,seed=r['seed'],epoch=r['epoch'],u=r['u'])
            if trial==info['trial']:
                for m,rec in r['observations'].items():
                    for d,value in rec['aux'].items():
                        tables['component_norms'].append(dict(seed=r['seed'],epoch=r['epoch'],u=r['u'],
                            mode=m,domain=d,native=rec['y'].get(d),component=value,cosine=rec['cosine'].get(d),
                            weighted=rec['ratio'][d]*coeff(m,info['weights']) if d in rec['ratio'] else None))
            for m,obs in r['updates'][trial].items():
                for domain in sorted(obs['pre']):
                    tables['virtual_adamw'].append(dict(**pos,method=m,domain=domain,clip=obs['clip'],
                        grad_norm_before=obs['pre'][domain],grad_norm_after=obs['post'][domain],
                        native_step=obs['shift'].get(domain),difference_J0=obs.get('diff_J0',{}).get(domain),
                        difference_S1=obs.get('diff_S1',{}).get(domain),descent=obs['D'].get(domain),
                        reused_J0=bool(trial and m=='J0')))
        for detail in v['decision']['details']:
            seed,m,ref,d,e=detail['key']
            for obs in detail['obs']:
                tables['descent_projection'].append(dict(trial=trial,seed=seed,method=m,reference=ref,
                    domain=d,epoch=e,**obs,regular_median=detail['median'],valid=detail['valid']))
    tables['calibration_strength'].extend(summarize(tables['gradient_calibration'],('family','mode','domain')))
    return info


def one_arm(study,task,weights,tables):
    method,s=task.split('_')
    seed=int(s)
    a=study.arms[task]
    eng=a['engineering']
    require(eng['weights']==([] if method=='J0' else weights),'coefficient mismatch')
    summary=Counter()
    seconds=[]
    clips=[]
    epochs=[]
    domain_peaks=[]
    watches=[]
    for seg in a['segments']:
        node=seg['node']
        for row in rows(seg):
            base=dict(method=method,seed=seed,u=row['step'],epoch=row['epoch'])
            summary['amp_skips']+=row['amp_skips']
            summary['images']+=row['images']
            summary['N_forwards']+=int(row['n_forward'])
            summary['both_active']+=int(all(row['active']))
            summary['neither_active']+=int(not any(row['active']))
            if row['contrast']:
                st,=row['contrast'].values()
                for k in ('positive','negative','within_source','positive_only','valid','anchors'):
                    summary[k]+=st[k]
                for i,v in enumerate(st['total_by_class']):
                    summary['valid_'+str(i)]+=v
            if row['spatial']:
                summary['roi']+=row['spatial']['roi']
            domain_peaks.append((row['peak_allocated'],row['peak_reserved']))
            seconds.append(row['seconds'])
            clips.append(row['clip'])
            if row['observation'] is None:
                continue
            watches.append(row['step'])
            tables['sparse_ratios'].extend(sparse(method,seed,row,weights))
            obs=row['observation']
            terms=obs['reconstruction']
            for d,err in terms['error'].items():
                require(obs.get('revision')=='P9-N2' and obs['independent']['exact'] or
                        err<=terms['limit'][d],'gradient sum')
                tables['gradient_consistency'].append(dict(**base,domain=d,error=err,limit=terms['limit'][d],
                    revision=obs.get('revision','P9-N1'),legacy_pass=err<=terms['limit'][d],
                    independent_error=obs.get('independent',{}).get('error',{}).get(d),
                    cosine=terms.get('cosine',{}).get(d),
                    movement=obs['movement'].get(d),clip=row['clip'],vjps=obs['vjps']))
            for m,rec in obs['ratios'].items():
                if m=='joint':
                    continue
                domain='projection' if m in ('S0','S1') else 'decoder'
                raw=rec['aux'][domain]
                value=raw*coeff(m,weights)
                tables['head_norms'].append(dict(**base,domain=domain,raw=raw,before_clip=value,
                    after_clip=value*row['clip'],update=obs['movement'][domain]))
        end=int(node.rsplit('_',1)[1])
        for e in range(end-24,end+1):
            ep=read(study.file(node,f'epoch_{e:03}.json'))
            require(ep['epoch']==e and ep['steps']==21,'epoch identity')
            epochs.append(ep)
    require(len(seconds)==4200 and summary['amp_skips']==0 and
            watches==([] if method=='J0' else PLAN['observations']),'formal data coverage')
    cost=sum(read(private()/'segments'/q['id']/'CLOSE.json')['seconds'] for q in a['segments'])
    period=sum(ep['seconds'] for ep in epochs)
    tables['training_resources'].append(dict(method=method,seed=seed,steps=len(seconds),observed=len(watches),
        images=summary['images'],supervised_seconds=cost,epoch_seconds=period,packet_seconds=sum(q['packet_seconds'] for q in epochs),
        step_seconds=sum(seconds),median_step_seconds=median(seconds),images_per_step_second=summary['images']/sum(seconds),
        images_per_supervised_second=summary['images']/cost,allocated_mib=max(x for x,_ in domain_peaks)/2**20,
        reserved_mib=max(y for _,y in domain_peaks)/2**20,clipped=sum(x<1. for x in clips),
        median_clip=median(clips),min_clip=min(clips),amp_skips=summary['amp_skips'],
        native_decay_factor=eng['decay'][2],projection_decay_factor=eng['decay'][0],decoder_decay_factor=eng['decay'][1]))
    p,d=eng['head_steps']
    tables['training_exposure'].append(dict(method=method,seed=seed,projection_steps=p,decoder_steps=d,
        projection_only=p-summary['both_active'],decoder_only=d-summary['both_active'],
        **{k:summary[k] for k in ('both_active','neither_active','N_forwards','positive','negative',
                                'within_source','positive_only','valid','anchors','roi')}))
    for i,v in enumerate(eng['anchors']):
        tables['anchor_exposure'].append(dict(method=method,seed=seed,class_index=i,
            eligible_instances=summary['valid_'+str(i)],anchors=v,
            share=v/summary['anchors'] if summary['anchors'] else None))
    for i,v in enumerate(eng['exposure'],1):
        tables['roi_exposure'].append(dict(method=method,seed=seed,decoder_label=i,targets=v))


def bill(study,tables):
    by_id={v['id']:key for key,v in study.receipts.items()}
    counts=Counter(engineering=cpu_count())
    seconds=0
    for p in sorted((private()/'segments').glob('*/CLOSE.json')):
        done=read(p)
        home=p.parent
        claim=read(home/'restored/CLAIM.json')
        require(done['claim']==sha256(home/'restored/CLAIM.json') and done['id']==home.name and
                done['ok']==(home.name in by_id),'task ledger')
        if done['ok']:
            require(claim['node']==by_id[home.name],'accepted node')
        else:
            require((home/'REPAIR.json').exists(),'failed attempt receipt')
        health=data_lines(home/'restored/health.jsonl')
        require(sha256(home/'MANIFEST.json')==done['manifest'] and
                sha256(home/'restored/health.jsonl')==read(home/'MANIFEST.json')['health.jsonl'][0],'health sample')
        logs=list((private()/'logs/archive').glob(home.name+'_*.json'))
        require(logs,'archive receipts')
        counts.update(done['charges'])
        seconds+=done['seconds']
        tables['accounting'].append(dict(node=claim['node'],stage=claim['stage'],accepted=done['ok'],
            claim=done['claim'],source=claim['commit'],supervised_seconds=done['seconds'],
            archive_seconds=sum(read(log)['total'] for log in logs),
            transfer_seconds=sum(read(log)['transfer'] for log in logs),
            bytes=sum(v[1] for v in read(home/'MANIFEST.json').values()),
            min_free_root=min(h['root'][0] for h in health),min_free_shm=min(h['shm'][0] for h in health),
            min_free_data=min(h['data'][0] for h in health),min_available_ram=min(h['available'] for h in health),
            **{k:done['charges'].get(k,0) for k in ('formal','replay','engineering','val','history_val',
                                                   'repair_val','diagnostics','combinations','virtual')}))
    final=read(private()/'ledger/UNBLIND.json')
    seconds+=final['probe']['seconds']
    require(physical_counts(dict(counts),{})==final['physical'] and seconds==final['telemetry']['gpu_seconds'],
            'accounting mismatch')
    return dict(seconds=seconds,counts=final['used'],physical=final['physical'],extra=final['non_effective'],cpu_engineering=cpu_count(),attempts=len(tables['accounting']))


def report(study):
    tables=defaultdict(list)
    info=trial_data(study,tables)
    for task in ARMS:
        one_arm(study,task,info['weights'],tables)
    tables['formal_strength'].extend(summarize(tables['sparse_ratios'],('method','component','domain')))
    accounting=bill(study,tables)
    pins={k:csv_once(PUBLIC/'training'/(k+'.csv'),rows) for k,rows in tables.items()}
    return seal(PUBLIC/'TRAINING.json',dict(protocol=PIN,unblind=study.pin,files=pins,
        weights=info['weights'],trial=info['trial'],accounting=accounting))


if __name__=='__main__':
    print(report(CompletedStudy()))
