"""Independent Windows replay acceptance using only TRAIN logs and sealed file identities."""
from .release_n2 import NODE,paths
from .qualification import check_rows,N2,REV
from .policy import private,read,OUT,seal,require,sha256,PIN
from .recovery import lines,tags
from .integrity import segment
from .archive import read_index
from .training import row_common


def recovered():
    root=private()
    r=read(root/'accepted'/(NODE+'.json'))
    job=segment(r)
    c=read(job/'CLAIM.json')
    b=root/'segments'/c['repair']
    fault=read(paths()[0])['incident']
    require(fault['failure']==sha256(b/'FAILURE.json') and c['observer']==REV and c['math']==N2['qualified']
            and c['weights']==N2['lambda'] and c['resample']==[1040] and c['resume_epoch']==45
            and c['prefix']==420 and c['replay_until']==1039,'recovery scope')
    doc=read(job.parent/'VERIFIED.json')
    require(read_index(job,read(job.parent/'MANIFEST.json'))==doc['content'] and
            len(c['reuse'])==76 and len(doc['predictions'])==20 and len(doc['states'])==5 and
            all(sha256(job/'run'/k)==v==sha256(b/'restored/run'/k) for k,v in c['reuse'].items()),'recovery archive')
    raw=lines(job/'run/charges.jsonl')
    require([q['tag'] for q in raw if q['kind']=='replay']==list(range(946,1040)) and
            [q['tag'] for q in raw if q['kind']=='formal']==list(range(1040,1051)) and
            [q['tag'] for q in raw if q['kind']=='diagnostics']==[1040] and
            [q['tag'] for q in raw if q['kind']=='val']==tags(45,50) and len(raw)==110,'charges')
    orig=lines(b/'restored/run/steps.jsonl')
    actual=lines(job/'run/steps.jsonl')
    check_rows(c,actual)
    require(len(orig)==514 and len(actual)==525 and orig[:420]==actual[:420] and
            all(row_common(x)==row_common(y) for x,y in zip(orig[420:],actual[420:514],strict=True)),'numerical replay')
    obs=actual[514]['observation']
    require(actual[514]['step']==1040 and all(fault['guard'][k]==obs['reconstruction'][k] for k in ('error','limit')),
            'old guard discrepancy')
    return seal(OUT/'engineering/N2_U1040.json',dict(protocol=PIN,observer=REV,node=NODE,
              archive=r['windows_index'],source=c['commit'],predecessor=fault['failure'],weights=c['weights'],
              old_guard_reproduced=True,unmodified_prefix=420,preserved_files=len(c['reuse']),
              preserved_val=16,exact_steps_replayed=94,charged=c['reserve'],signed_observation=obs,status='PASS'))


def smoke():
    from .engineering_evidence import collect
    from .gradient_hold import released
    from .qualification import validate
    from .policy import PLAN
    tasks={}
    for p in paths()[1:]:
        node=p.stem
        old=read(p)
        require(released(p),'unreleased failure')
        cold=node.replace('smoke_','cold_')
        audit=collect([node,cold])
        r=read(private()/'accepted'/(node+'.json'))
        job=segment(r)
        c=read(job/'CLAIM.json')
        require(c['observer']==REV and c['weights']==N2['lambda'] and c['math']==N2['qualified']
                and c['init']==read(private()/'segments'/old['id']/'restored/CLAIM.json')['init'],
                'changed identity')
        data=lines(job/'run/steps.jsonl')
        original=lines(private()/'segments'/old['id']/'restored/run/steps.jsonl')
        require(len(data)==106 and len(original)==old['attempted']-1 and
                all(row_common(v)==row_common(w) for v,w in zip(original,data[:len(original)],strict=True)),
                'prior numerical drift')
        check_rows(c,data)
        points=[v for v in data if v['observation']]
        require([v['step'] for v in points]==[u for u in PLAN['observations'] if u<=106],'smoke observations')
        obs=data[old['attempted']-1]['observation']
        require(all(obs['reconstruction'][k]==old['guard'][k] for k in ('error','limit')),'old error mismatch')
        tasks[node]=dict(windows=audit,prior_failure=old['failure'],prefix=len(original),reproduced=old['attempted'],
                         legacy_failed=obs['reconstruction']['legacy_failed'],exact_joint=len(points),
                         min_native_cosine=min(v['observation']['reconstruction']['cosine']['native'] for v in points))
    return seal(OUT/'engineering/N2_SMOKE.json',dict(protocol=PIN,observer=REV,status='PASS',tasks=tasks))


if __name__=='__main__':
    import sys
    print({'formal':recovered,'smoke':smoke}[sys.argv[1]]())
