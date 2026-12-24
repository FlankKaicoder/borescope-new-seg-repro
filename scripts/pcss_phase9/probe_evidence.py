"""Bind numerical qualification to immutable failed and successful training records plus G5."""
from .policy import private,read,sha256,seal,PIN,require,OUT
from .probe_link import CASES
from .engineering_evidence import ticket,data_lines
from .archive import read_index
from .measurement import fetch_cache
from .integrity import segment


def evidence():
    from tools.exp18.checkpoint import state_hash,_tree
    a=private()
    home=a/'diagnostics/probe_001'
    src=home/'restored'
    v=read(home/'VERIFIED.json')
    c=read(src/'CLAIM.json')
    closed=read(home/'CLOSE.json')
    require(v['closed']==sha256(home/'CLOSE.json') and closed['manifest']==sha256(home/'MANIFEST.json')
            and v['content']==read_index(src,read(home/'MANIFEST.json')) and closed['ok']
            and closed['claim']==sha256(src/'CLAIM.json') and c['protocol']==PIN and c['seed']==142
            and closed['val']==closed['adamw']==0,'diagnostic chain')
    ref=ticket('calibrate')
    run=segment(ref)/'run'
    decision=read(run/'LAMBDA.json')
    require(ref['decision']==sha256(run/'LAMBDA.json') and decision['cache_manifest']==sha256(run/'CACHE.json')
            and c['weights']==decision['weights'] and decision['trial']==0
            and decision['evidence']==sha256(run/'VIRTUAL_0.json'),'G5 identity')
    row,=[r for r in read(run/'collect_142_000/MEASURED.json')['rows'] if r['u']==1]
    key='g_142_000_0001'
    cache=read(run/'CACHE.json')[key]
    g=fetch_cache(a/'gradients'/ref['id']/'restored'/(key+'.pt'),cache)
    hashes={k:state_hash(_tree(t,native=True)) for k,t in g.items()}
    checked=set()
    cases={}
    for case in c['cases']:
        name=case['label']
        arm,u=CASES[name]
        d=src/'run'/name
        doc=read(d/'DONE.json')
        require(case==doc['case'] and (case['arm'],case['u'])==(arm,u) and
                doc['records']=={x:sha256(d/(x+'.json')) for x in 'AEF'},'bound case')
        actual,fp,control=[read(d/(x+'.json')) for x in 'AEF']
        path=a/'segments'/case['state']
        claim=read(path/'restored/CLAIM.json')
        require(sha256(path/'CLOSE.json')==case['state_close'] and claim['math']==decision['math']
                and claim['weights']==c['weights'] and claim['task']==arm+'_142','case identity')
        failed=name not in ('S0_U1','S1_U1')
        if failed:
            p=a/'ledger/holds'/('smoke_'+arm+'_142.json')
            old=read(p)
            require(old['attempted']==u and old['id']==case['state'],'incident')
            guard=old['guard']
        else:
            p=path/'restored/run/steps.jsonl'
            first=data_lines(p)[0]
            require(first['step']==u==1,'control U1')
            guard=first['observation']['reconstruction']
        b=actual['A_B']
        require(b['error']==guard['error'] and guard['limit']=={k:1.e-7+.01*v for k,v in b['denominator'].items()},
                'historical residual not reproduced')
        breached=[k for k,x in b['error'].items() if x>guard['limit'][k]]
        require(bool(breached)==failed and actual['input']==control['input']==fp['input'] and
                actual['tf32']==[False,True] and fp['tf32']==[False,False] and fp['scale']==1.
                and actual['A_D']['exact'] and fp['A_D']['exact'] and control['A_F']['exact']
                and control['state_agreement'] and actual['after']==control['after'],'path disagreement')
        baseline=fp['A_B']
        require(all(e<=1.e-7+1.e-4*baseline['denominator'][k] for k,e in baseline['error'].items()),
                'internal FP32 linearity')
        if u==1:
            for k,digest in actual['hashes'].items():
                require(hashes[k]==digest and actual['losses'][k]==row['loss'][k],'G5 vector mismatch '+k)
                checked.add(k)
        cases[name]=dict(original=sha256(p),records=doc['records'],legacy_fail=breached,
             same_state=control['state_agreement'],A_F=control['A_F'],g5_exact=u==1,
             amp={k:x for k,x in actual.items() if k not in ('proto','after','input')},
             fp32={k:x for k,x in fp.items() if k not in ('proto','after','input')})
    require(checked==set(hashes)=={'Y','S0','S1','A','AN'} and set(cases)==set(CASES),'coverage')
    return seal(OUT/'engineering/AMP_PROBE_001.json',dict(protocol=PIN,archive=sha256(home/'VERIFIED.json'),
        worker=c['commit'],seed=142,engineering=c['engineering'],decision=ref['decision'],cache=cache['sha'],
        weights=c['weights'],g5_u1=hashes,cases=cases,events=closed['events'],seconds=closed['seconds'],
        adamw=0,val=0,status='PASS'))


if __name__=='__main__':
    print(evidence())
