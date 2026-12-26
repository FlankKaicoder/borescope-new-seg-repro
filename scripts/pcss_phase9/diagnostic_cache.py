"""One exact disposable PCH of the finished diagnostic. Never target job files or a historical path."""
from pathlib import Path
import json
import time
from .policy import ROOT,PY,OUT,STO,PIN,private,read,sha256,require,seal,digest,sync
from .rotation import HEADER,HEADER_SHA,PCH

TICKET='LEGACY_1798274463719940500'
NODE='formal_SP_142_200'
DEPLOYED='83710b568e7ab41a7b59eece1d9feb67fd396bc7'
OWNER='probe_001'
TARGET=['76fb3728ba4009b4e4c59a17da3d3e4a68539cb69977aad240dc48544a3a9a06',115198612]


def scope(manifest,proof):
    require('A' in STO['allow'] and manifest[HEADER][:2]==[HEADER_SHA,44] and
            manifest[PCH][:2]==TARGET and proof['id']==OWNER and proof['ok'] and
            proof['adamw']==proof['val']==0 and proof['events']['backward']>0,'diagnostic identity')


def remote_action(req):
    import os,fcntl
    from .authority import authority
    from .supervise import validate_sources,accepted
    from .resources import snapshot,bind,forecast,gaps
    from .rotation import no_open,idle_owners,identity
    from .queue import graph
    gate=(ROOT/'GPU.lock').open('rb')
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(validate_sources()['commit']==DEPLOYED and authority(server=True)==req['authority'] and
            req['script']==_script_pin and req['protocol']==PIN,'identity')
    require(set(graph()['order'])-{p.stem for p in (ROOT/'accepted').glob('*.json')}=={NODE} and
            all((p/'CLOSE.json').is_file() for p in (ROOT/'jobs').iterdir()) and
            not list((ROOT/'dispatch').glob(NODE+'_*')),'pending work')
    require(digest({k:accepted(k) for k in graph()['order'] if k!=NODE})==req['accepted'],'owner mismatch')
    retired=ROOT/'rotations'/TICKET
    old=read(retired.with_suffix('.json'))
    require(old['node']==NODE and old['ticket']==TICKET and digest(old)==req['canonical'] and
            sha256(retired.with_suffix('.json'))==req['remote_hash'] and
            old['maxima']==req['maxima'] and retired.resolve(strict=True)==retired and
            {f.name for f in retired.iterdir()}<={'RECONCILED.json'},'legacy operation had side effects')
    history={}
    for path in (ROOT/'rotations').glob('LEGACY_*/*.intent'):
        r=read(path)
        require(read(path.with_suffix('.done'))['intent']==sha256(path) and r['path'] not in history,'legacy chain')
        history[r['path']]=r['identity'][:2]
    require(len(history)==STO['historic_count'] and history=={k:x[:2] for k,x in old['historical']['table'].items()},
            'unexpected legacy inventory')
    refusal=dict(protocol=PIN,ticket=TICKET,status='ABORTED_BEFORE_INVENTORY',completed=0,intents=0,
                 reason='exhausted_authorized_replicas',request=req['remote_hash'],review=req['review'])
    seal(retired/'RECONCILED.json',refusal)
    base=ROOT/'diagnostics'/OWNER
    c=read(base/'CLOSE.json')
    idx=read(base/'MANIFEST.json')
    scope(idx,c)
    require(c['manifest']==sha256(base/'MANIFEST.json')==req['manifest'] and
            c['claim']==sha256(base/'CLAIM.json') and sha256(base/'CLOSE.json')==req['close'],'archive')
    target=base/PCH
    token=ROOT/'diagnostic_cache'
    intent=token/'INTENT.json'
    done=token/'DONE.json'
    need=forecast(5,10,**old['maxima'])
    def measure():
        s=snapshot()
        bind(s,old['origin'])
        gap=gaps(s,need)
        require(s['gpu'][2]==0 and s['gpu'][0]>=STO['min_gpu_mib'] and not gap['data'] and not gap['shm'],
                'changed occupancy')
        return dict(host=s,gap=gap)
    def verify():
        require(identity(base/HEADER)==idx[HEADER][1:] and sha256(base/HEADER)==HEADER_SHA and
                identity(target)==idx[PCH][1:] and sha256(target)==TARGET[0] and
                target.stat().st_dev==old['origin']['root'][2],'changed PCH')
        with target.open('rb') as f:
            require(f.read(8)==b'gpch+014','file signature')
        idle_owners([target])
        no_open({tuple(idx[PCH][2:4])})
    if not done.exists():
        if os.path.lexists(target):
            verify()
            s=measure()
            require(target.stat().st_blocks*512>=s['gap']['root']>0,'no matching system volume gap')
            if not intent.exists():
                seal(intent,dict(kind='A',name=PCH,request=req,identity=idx[PCH],before=s,need=need,at=time.time()))
            require(read(intent)['request']==req and read(intent)['identity']==idx[PCH],'conflicting intent')
            verify()
            require(measure()['gap']['root']>0 and identity(target)==idx[PCH][1:],'final identity or deficit')
            target.unlink()
            sync(target.parent)
            result='retired'
        else:
            require(intent.exists() and read(intent)['request']==req,'unknown removal')
            result='absent_after_intent'
        require(not os.path.lexists(target) and sha256(base/HEADER)==HEADER_SHA,'removal scope')
        seal(done,dict(intent=sha256(intent),after=measure(),result=result,at=time.time()))
    require(not os.path.lexists(target) and read(intent)['request']==req and
            read(done)['intent']==sha256(intent),'final state')
    return dict(refusal=refusal,done=read(done),intent=read(intent))


def execute():
    import msvcrt,subprocess
    from .archive import read_index
    from .coordinator import closed,maxima,root_for,env
    from .authority import authority
    from .link import remote,readback
    from .queue import graph
    ledger=private()/'ledger'
    with (ledger/'coordinator.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        source=Path(__file__)
        require(source.read_bytes()==subprocess.check_output(['git','show','HEAD:scripts/pcss_phase9/diagnostic_cache.py']),
                'committed operator')
        marks=closed()
        require(set(graph()['order'])-set(marks)=={NODE} and len(marks)==129 and
                not list((ledger/'dispatch').glob(NODE+'_*')),'last node only')
        for p in (ledger/'dispatch').glob('*.json'):
            require(p.with_suffix('.committed').exists()!=p.with_suffix('.reconciled').exists(),'unresolved job')
        local=private()/'diagnostics'/OWNER
        idx=read(local/'MANIFEST.json')
        doc=read(local/'VERIFIED.json')
        scope(idx,read(local/'CLOSE.json'))
        require(doc['closed']==sha256(local/'CLOSE.json') and
                doc['content']==read_index(local/'restored',idx),'diagnosis readback')
        error=private()/'logs/coordinator/1798259795816.err'
        old=ledger/'rotation'/(TICKET+'.json')
        folder=ledger/'rotation/interrupted'/TICKET
        require(b'ValueError: insufficient authorized space' in error.read_bytes() and not old.with_suffix('.end').exists()
                and read(old)['maxima']==maxima(marks),'refusal origin')
        review=seal(folder/'PRE_RETRY.json',dict(original=read(old),error=sha256(error)))
        req=dict(old=sha256(old),protocol=PIN,script=sha256(source),review=review,authority=authority(),
                 canonical=digest(read(old)),remote_hash='d28f8579b7833348c298ddca0497f30b398981a2dc314d1356a53d711c4ed134',
                 maxima=maxima(marks),accepted=digest({k:r['id'] for k,r in marks.items()}),close=doc['closed'],
                 manifest=sha256(local/'MANIFEST.json'),windows_index=sha256(local/'VERIFIED.json'))
        code=f'_script_pin={req["script"]!r}\n__package__="scripts.pcss_phase9"\n'.encode()+source.read_bytes()
        code+=b'\nprint(json.dumps(remote_action('+repr(req).encode()+b')))\n'
        result=json.loads(remote(env(root_for(DEPLOYED))+f'{PY} -B -',code))
        require(result['refusal']==readback(ROOT/'rotations'/TICKET/'RECONCILED.json') and
                result['refusal']['review']==review,'refusal recovery')
        refusal=seal(folder/'RECONCILED.json',result['refusal'])
        for k in ('intent','done'):
            name=k.upper()+'.json'
            require(result[k]==readback(ROOT/'diagnostic_cache'/name),'cache ledger')
            seal(ledger/'diagnostic_cache'/name,result[k])
        before=result['intent']['before']['gap']['root']
        after=result['done']['after']['gap']
        require(before>0 and not any(after.values()) and read_index(local/'restored',idx)==doc['content'],'verified capacity')
        return seal(OUT/'engineering/DIAGNOSTIC_CACHE.json',dict(protocol=PIN,owner=OWNER,request=TICKET,refusal=refusal,
                    node=NODE,authorized='A',count=1,cache_sha256=TARGET[0],bytes=TARGET[1],index=req['windows_index'],
                    gap_before=before,gap_after=after,history_removed=0,script=req['script'],receipt=digest(result)))


if __name__=='__main__' and not globals().get('_script_pin'):
    print(execute())
