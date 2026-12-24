"""Reconcile a refused rotation with zero intents. Signal only an identified stale export reader."""
from pathlib import Path
import json
import os
import time
import signal
from .policy import ROOT,PIN,OUT,PY,read,require,sha256,seal,safe_id,private


def stale(pid,birth,home,inventory,ack):
    p=Path('/proc')/str(pid)
    if not p.exists():
        return None
    s=(p/'stat').read_text().split()
    if int(s[21])!=birth:
        return None
    require((p/'exe').resolve()==Path('/usr/bin/tar') and (p/'cwd').resolve()==home
            and (p/'cmdline').read_bytes()==b'tar\x00-cf\x00-\x00--no-recursion\x00--null\x00-T\x00-\x00'
            and (Path('/proc')/s[3]/'comm').read_text().strip()=='sshd' and s[4]==s[5]==str(pid)
            and os.readlink(p/'fd/1').startswith('pipe:') and (p/'wchan').read_text().strip()=='pipe_write',
            'not the stalled, read-only SSH exporter')
    f=(p/'fd/3').resolve(strict=True)
    member=f.relative_to(home).as_posix()
    detail=dict(line.split(':',1) for line in (p/'fdinfo/3').read_text().splitlines())
    require(member in inventory and f.stat().st_ino==inventory[member][3] and
            f.stat().st_dev==inventory[member][2] and int(detail['flags'],8)&os.O_ACCMODE==os.O_RDONLY
            and (p/'stat').read_text().split()[21]==str(birth),'file reader identity')
    return dict(pid=pid,birth=birth,member=member,offset=int(detail['pos']),ack=ack['windows_index'])


def recover(req):
    import fcntl
    from .supervise import validate_sources
    from .resources import snapshot,bind
    gate=(ROOT/'GPU.lock').open('rb')
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(validate_sources()['commit']==req['deployment'] and req['protocol']==PIN and
            all((p/'CLOSE.json').is_file() for p in (ROOT/'jobs').iterdir()),'unsettled jobs')
    key=safe_id(req['ticket'])
    dest=ROOT/'rotations'/key
    ticket=read(dest.with_suffix('.json'))
    require(not list(dest.iterdir()) and ticket==req['original'] and ticket['ticket']==key and
            ticket['node']==req['node'] and not (ROOT/'accepted'/(safe_id(req['node'])+'.json')).exists(),
            'rotation already began')
    host=snapshot()
    bind(host,ticket['origin'])
    ack=req['ack']
    job=ROOT/'jobs'/safe_id(ack['id'])
    close=read(job/'CLOSE.json')
    require(close['ok'] and ack==ticket['verified'][ack['id']]==read(ROOT/'accepted'/(safe_id(ack['node'])+'.json'))
            and close['manifest']==ack['manifest']==sha256(job/'MANIFEST.json')
            and ack['close']==sha256(job/'CLOSE.json') and req['script']==_script_pin,'owner drift')
    files=read(job/'MANIFEST.json')
    pid,birth=req['pid'],req['birth']
    name=ROOT/'transport'/key
    proof=stale(pid,birth,job,files,ack)
    decision='already_exited'
    if proof is not None:
        time.sleep(5)
        require(stale(pid,birth,job,files,ack)==proof,'reader resumed')
        seal(name/'INTENT.json',dict(request=req,proof=proof,action='SIGTERM stale tar only'))
        # This Python distribution lacks pidfd bindings. Immediately recheck process birth and pinned fd.
        require(pid>1 and stale(pid,birth,job,files,ack)==proof,'identity changed before SIGTERM')
        os.kill(pid,signal.SIGTERM)
        for _ in range(40):
            try:
                line=Path('/proc',str(pid),'stat').read_text().split()
            except FileNotFoundError:
                break
            if line[21]!=str(birth) or line[2]=='Z':
                break
            time.sleep(.2)
        else:
            raise ValueError('signal not confirmed')
        decision='stalled_reader_terminated'
    require(not list(dest.iterdir()),'unexpected work during rejection')
    report=dict(protocol=PIN,ticket=key,review=req['review'],status='ABORTED_BEFORE_INVENTORY',
                completed=0,intents=0,proof=proof,action=decision,request=sha256(dest.with_suffix('.json')))
    seal(dest/'RECONCILED.json',report)
    return report


def reconcile(deployment,key,owner,pid,birth,error):
    import subprocess
    from .link import remote,readback
    from .coordinator import root_for,env
    from .rotation import verify_local
    import msvcrt
    ledger=private()/'ledger'
    with (ledger/'coordinator.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        base=ledger/'rotation'
        src=Path(__file__)
        require(src.read_bytes()==subprocess.check_output(['git','show','HEAD:scripts/pcss_phase9/stalled_export.py']),
                'audited source required')
        ticket=read(base/(safe_id(key)+'.json'))
        loc=base/'interrupted'/key
        ack=verify_local(safe_id(owner))
        journal=private()/'logs/coordinator'/(safe_id(error)+'.err')
        require(b'ValueError: held fd' in journal.read_bytes() and ticket['verified'][owner]==ack
                and not (base/(key+'.end')).exists() and not (private()/'accepted'/(ticket['node']+'.json')).exists(),
                'unexpected failure')
        proof=dict(ticket=key,protocol=PIN,script=sha256(src),pid=pid,birth=birth,
                   node=ticket['node'],original=ticket,ack=ack,deployment=deployment,error=sha256(journal))
        previous=loc/'PRE_RETRY.json'
        if previous.exists():
            prior=read(previous)
            require(all(v==prior[k] for k,v in proof.items() if k!='script'),'original refusal')
            review=sha256(previous)
            seal(loc/'TRANSPORT_RUNTIME.json',dict(prior=review,script=proof['script'],
                                                  reason='Python lacks pidfd bindings'))
        else:
            review=seal(previous,proof)
        code=b'_script_pin='+repr(sha256(src)).encode()+b'\n__package__="scripts.pcss_phase9"\n'+src.read_bytes()
        code+=b'\nprint(json.dumps(recover('+repr(dict(proof,review=review)).encode()+b')))\n'
        result=json.loads(remote(env(root_for(deployment))+f'{PY} -B -',code,timeout=120))
        require(result==readback(ROOT/'rotations'/key/'RECONCILED.json') and result['review']==review
                and result['completed']==result['intents']==0,'reconcile receipt')
        pin=seal(loc/'RECONCILED.json',result)
        return seal(OUT/'engineering'/('TRANSPORT_'+key+'.json'),dict(protocol=PIN,origin=ack['close'],
                    index=ack['windows_index'],receipt=pin,script=sha256(src),completed=0,action=result['action']))
