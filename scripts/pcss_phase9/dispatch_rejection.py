"""Windows-only evidence for a RAM rejection before any formal job was created."""
import argparse
import json
import re
from .coordinator import closed, env, root_for
from .gradient_hold import active_holds
from .link import remote
from .policy import (ROOT, OUT, PY, PIN, OPS_PIN, private, require, read, safe_id,
                     sha256, seal, digest)
from .queue import graph, next_node


def verify_refusal(args,pid,e):
    key=args['id']
    node=args['node']
    require(e['args']==args and e['id']==key and e['pid']==pid and
            key.startswith(node+'_') and graph()['nodes'][node]['stage'] in ('formal','smoke','cold'),'refusal binding')
    require(e['absent'] and e['exited'] and e['unclaimed'] and e['unaccepted'] and e['no_open'] and
            e['lock'] and e['verified_source']==args['commit'],'not an unclaimed request')
    trace=e['error']['trace']
    error='ValueError: cgroup reserve including packets'
    require(trace.count('Traceback (most recent call last):')==1 and trace.rstrip().endswith('\n'+error)
            and 'in supervise\n    c=request(args)' in trace and 'in request\n    admit(s,need)' in trace
            and 'in admit\n    require(s[' in trace and e['log'].endswith(trace[trace.index('  File '):])
            and e['log'].count('Traceback (most recent call last):')==1,'unexpected supervisor failure')


CHECK=r"""
import fcntl
import json
import os
from pathlib import Path
from scripts.pcss_phase9.policy import ROOT,read,require,sha256
from scripts.pcss_phase9.supervise import account,validate_sources
from scripts.pcss_phase9.operations import server_dispatch
from scripts.pcss_phase9.resources import snapshot,bind
lock=(ROOT/'GPU.lock').open('r')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
d=ROOT/'dispatch'
files=[d/(key+x) for x in ('.json','.error','.log')]
for f in files:
    require(f.resolve(strict=True)==f and f.is_file() and f.stat().st_nlink==1,'dispatch file')
a=read(files[0])
server_dispatch(a)
src=validate_sources()
g=ROOT/'admission'/a['gate']/'PASS.json'
require(a['gate_sha']==sha256(g) and read(g)['source']==src['commit'],'admission identity')
current=snapshot()
bind(current,read(g)['host'])
used,_=account(a['cpu'])
jobs=list((ROOT/'jobs').iterdir())
prior={}
for j in jobs:
    old=read(j/'CLAIM.json')
    if old['node']!=a['node']:
        continue
    end=read(j/'CLOSE.json')
    remedy=ROOT/'repairs'/(j.name+'.json')
    require(j.name!=key and old['id']==j.name and not end['ok'] and end['claim']==sha256(j/'CLAIM.json') and
            read(remedy)['close']==sha256(j/'CLOSE.json') and read(remedy)['id']==j.name and
            read(remedy)['manifest']==end['manifest']==sha256(j/'MANIFEST.json'),'prior unresolved claim')
    prior[j.name]=sha256(remedy)
print(json.dumps(dict(id=key,pid=pid,args=a,lock=True,verified_source=src['commit'],used=used,
    error=read(files[1]),log=files[2].read_text(encoding='utf8'),raw=[sha256(f) for f in files],
    absent=not os.path.lexists(ROOT/'jobs'/key),exited=not Path('/proc',pid).exists(),
    unclaimed=all(j.name!=key and read(j/'CLAIM.json')['id']!=key for j in jobs),prior=prior,
    unaccepted=not os.path.lexists(ROOT/'accepted'/(a['node']+'.json')),
    no_open=all((j/'CLOSE.json').is_file() for j in jobs))))
"""


def reconcile(key):
    import msvcrt
    ledger=private()/'ledger'
    with (ledger/'coordinator.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        path=ledger/'dispatch'/(safe_id(key)+'.json')
        args=read(path)
        node=args['node']
        pid=read(path.with_suffix('.pid'))['pid']
        require(re.fullmatch('[0-9]+',pid) and args['id']==key and args['protocol']==PIN
                and args['operations']==OPS_PIN and args['graph']==digest(graph())
                and read(path.with_suffix('.launch'))['request']==sha256(path),'dispatch')
        holds=active_holds()
        complete=closed()
        require(node not in complete and node not in holds and all(d in complete for d in graph()['nodes'][node]['deps'])
                and not (private()/'segments'/key).exists()
                and not path.with_suffix('.committed').exists(),'ineligible request')
        src=f'key={key!r}\npid={pid!r}\n'+CHECK
        command=env(root_for(args['commit']))+f'{PY} -B -'
        proof=json.loads(remote(command,src.encode()))
        verify_refusal(args,pid,proof)
        for previous,pin in proof['prior'].items():
            fix=private()/'segments'/safe_id(previous)/'REPAIR.json'
            require(pin==sha256(fix)==read(ledger/'dispatch'/(previous+'.reconciled'))['sha']
                    and read(fix)['id']==previous and read(fix)['failure']==sha256(fix.parent/'FAILURE.json'),
                    'unreconciled earlier owner')
        reason=seal(ledger/'rejections'/(key+'.json'),proof)
        decision=dict(protocol=PIN,operations=OPS_PIN,node=node,source=args['commit'],
                      request=sha256(path),evidence=reason,server_counters=proof['used'],
                      status='REJECTED_BEFORE_CLAIM',charges={},resume='last accepted segment')
        record=seal(OUT/'engineering'/('REJECTED_'+key+'.json'),decision)
        return seal(path.with_suffix('.reconciled'),dict(sha=reason,public=record,
                     action='rejected_unclaimed_capacity_check'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('key')
    print(reconcile(parser.parse_args().key))
