"""Prior claims remain failed. Cross-host signed remediation permits one new claim at a time."""
import argparse
from .authority import authority,ENGINEERING
from .policy import PIN,ROOT,OUT,safe_id,private,read,require,seal,sha256
from .qualification import N2,qualified,REV
from .archive import read_index
from .link import upload,readback
from .gradient_hold import evidence,measure
from .recovery import lines,schedule

NODE='formal_S1_142_050'


def review(path):
    h=read(path)
    formal=path.name=='HOLD.json'
    if formal:
        require(h['node']==NODE and sha256(path)==ENGINEERING['prior_hold'] and
                h==read(OUT/'engineering/HOLD_U1040.json'),'archived U1040')
        key=safe_id(path.parent.name)
        failure=h['incident']['failure']
    else:
        key=safe_id(h['id'])
        require(h==evidence(key,archival=True) and
                sha256(path)==read(OUT/'engineering'/('HOLD_'+path.name))['private_receipt'],'archived Smoke')
        failure=h['failure']
    home=private()/'segments'/key
    folder=home/'restored'
    dispatch=private()/'ledger/dispatch'/(key+'.json')
    doc=read(home/'FAILURE.json')
    c=read(folder/'CLAIM.json')
    end=read(home/'CLOSE.json')
    require(end['ok'] is False and not (folder/'run/DONE.json').exists() and doc['protocol']==PIN and
            c['id']==doc['id']==end['id']==read(dispatch)['id']==key and
            c['node']==doc['node']==read(dispatch)['node']==h['node'] and
            doc['manifest']==end['manifest']==sha256(home/'MANIFEST.json') and doc['close']==sha256(home/'CLOSE.json') and
            sha256(home/'FAILURE.json')==failure and end['claim']==sha256(folder/'CLAIM.json') and
            c['math']==N2['original'] and c['weights']==N2['lambda'] and
            not dispatch.with_suffix('.committed').exists(),'fault lineage')
    if formal:
        require(doc['content']==read_index(folder,read(home/'MANIFEST.json')) and
                measure((folder/'worker.log').read_text(encoding='utf8',errors='replace'))==h['incident']['guard'],
                'U1040 evidence')
        s=schedule(c,45,lines(folder/'run/steps.jsonl'),lines(folder/'run/charges.jsonl'),resample=True)
        require(s==dict(resume_epoch=45,prefix=420,replay_until=1039,repeat_val=[],seen=[],resample=[1040],
                        reserve=dict(formal=11,replay=94,val=4,diagnostics=1)),'unexpected continuation')
        for epoch,pin in h['incident']['sealed_checkpoints'].items():
            require(sha256(folder/f'run/checkpoints/E{int(epoch):03}.pt')==pin,'sealed state changed')
    else:
        s=dict(fresh=True,recheck=h['attempted'])
    return key,doc,s


def release(path,commit,gate):
    key,doc,scope=review(path)
    home=private()/'segments'/key
    dispatch=private()/'ledger/dispatch'/(key+'.json')
    local=private()/'ledger/releases'/(key+'.json')
    g=private()/'ledger'/('gate_'+safe_id(gate)+'.json')
    require(read(g)['source']==commit and read(g)['pass_cpu'] and qualified()==REV,'missing admission')
    require(readback(ROOT/'jobs'/key/'CLOSE.json')==read(home/'CLOSE.json'),'original remote closure')
    reg=OUT/'OFFLINE_M34.json'
    v=read(reg)
    require(v['status']=='PASS' and v['observer']==REV and v['probe']==N2['probe'],'regression evidence')
    require(local.exists() or not (private()/'accepted'/(doc['node']+'.json')).exists(),'already completed')
    fix=dict(protocol=PIN,id=key,close=doc['close'],manifest=doc['manifest'],failure=sha256(home/'FAILURE.json'),
             cause='AMP weighted reverse differs from post-scaling component VJPs',
             repair='P9-N2 independent multi-output VJP with archived legacy residual and unchanged optimizer',
             regression=sha256(reg),commit=commit,source=sha256(path),observer=REV,gate=sha256(g),
             scope=scope,probe=N2['probe'],engineering=authority())
    dest=ROOT/'repairs'/(key+'.json')
    receipt=home/'REPAIR.json'
    pin=seal(receipt,fix)
    require(upload(dest,receipt.read_bytes())==pin and readback(dest)==fix,'dual repair receipt')
    mark=seal(dispatch.with_suffix('.reconciled'),dict(sha=pin,action='retry_from_closed_boundary'))
    return seal(local,dict(source=sha256(path),id=key,repair=pin,reconciled=mark,observer=REV,scope=scope))


def paths():
    ledger=private()/'ledger'
    formal,=list((ledger/'incidents').glob(NODE+'_*/HOLD.json'))
    smoke=sorted((ledger/'holds').glob('smoke_*.json'))
    require(len(smoke)==9,'cohort')
    return [formal,*smoke]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=('formal','smoke'))
    p.add_argument('commit')
    p.add_argument('gate')
    opt=p.parse_args()
    for path in (paths()[:1] if opt.part=='formal' else paths()[1:]):
        print(path.name,release(path,opt.commit,opt.gate),flush=True)
