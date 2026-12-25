"""Durable Windows coordination. On disconnect, reattach to a previously dispatched job only."""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from .link import remote,readback,upload
from .archive import accept
from .operations import OPS_PIN,local_policy,authorize_dispatch
from .rotation import verify_local
from .resources import forecast,gaps,windows_space,admit,bind
from .policy import (ROOT,PY,OUT,PIN,PLAN,HOST,GIB,CAL,read,private,seal,sha256,digest,safe_id,latest,require)
from .queue import next_node,graph


def retry(fn):
    """Only for reads and content-addressed, replay-safe transfers. Never repeat worker launch."""
    for delay in (10,20,40,80,160,300,*([600]*72),None):
        try:
            return fn()
        except (RuntimeError,subprocess.TimeoutExpired) as ex:
            if delay is None or not any(x in str(ex).lower() for x in
                  ('connection reset','connection timed out','reset by peer','connection closed','broken pipe','timed out',
                   'connection unexpectedly closed','temporary failure','connection refused','connection aborted','could not resolve hostname')):
                raise
            seal(private()/f'logs/retry/{time.time_ns()}.json',dict(reason=str(ex),delay=delay))
            time.sleep(delay)


def receipt(path,doc):
    return upload(path,json.dumps(doc,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())


def root_for(commit):
    require(re.fullmatch('[a-f0-9]{40}',commit),'source version')
    dep=read(private()/f'ledger/deploy_{commit[:12]}.json')
    require(dep['commit']==commit and dep.get('operations')==OPS_PIN and dep.get('start')==local_policy(),
            'stale deployment')
    return ROOT/f'src_{commit[:12]}/code'


def env(code):
    return f'''cd {code}
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH={code}
export GIT_OPTIONAL_LOCKS=0
unset PYTHONOPTIMIZE TORCH_CUSTOM_PYTHONPATH
sha256sum --check --strict --quiet ../SOURCES
'''


def admit_cpu(commit,attempt):
    code=root_for(commit)
    name=safe_id(commit[:12]+'_'+str(attempt))
    path=ROOT/'admission'/name
    cmd=env(code)+f'''mkdir -p {ROOT}/admission {ROOT}/dispatch {ROOT}/jobs {ROOT}/accepted {ROOT}/rotations
mkdir {path}
export YOLO_CONFIG_DIR={path}/yolo XDG_CACHE_HOME={path}/cache MPLCONFIGDIR={path}/mpl TMPDIR={path}
{PY} -B -m scripts.pcss_phase9.admission {path} >{path}/stdout 2>{path}/stderr
cat {path}/PASS.json'''
    resp=json.loads(remote(cmd,timeout=900))
    require(resp['protocol']==PIN and resp['operations']==OPS_PIN and resp['start']==local_policy()
            and resp['source']==commit and resp['pass_cpu'],'CPU gate')
    gate=private()/f'ledger/gate_{name}.json'
    sig=seal(gate,resp)
    require(remote(f'sha256sum {path}/PASS.json').decode().split()[0]==sig,'CPU evidence transfer')
    print('PASS CPU',name,sig,flush=True)


def closed():
    d={}
    for p in (private()/'accepted').glob('*.json'):
        x=read(p)
        require(x['node']==p.stem and x['protocol']==PIN,'receipt namespace')
        d[p.stem]=x
    return d


def maxima(receipts):
    ret=dict(pt=0,standard=0,fixed=0)
    for item in receipts.values():
        if item['node']=='calibrate':
            continue
        path=private()/'segments'/item['id']/'MANIFEST.json'
        require(sha256(path)==item['manifest'],'archive manifest')
        for k,v in read(path).items():
            group='pt' if k.endswith('.pt') else 'standard' if k.endswith('_STANDARD.npz') else 'fixed' if k.endswith('_FIXED.npz') else None
            if group:
                ret[group]=max(ret[group],v[1])
    return ret


def live(code):
    cmd=env(code)+f'''{PY} -B -c 'from scripts.pcss_phase9.resources import snapshot; import json; print(json.dumps(snapshot()))' '''
    return json.loads(remote(cmd))


def final_capacity(code,host,need):
    # Mirror server admission AFTER hashing and rotation, before creating any dispatch.
    for pause in (0,10,20,None):
        if pause:
            time.sleep(pause)
        now=live(code)
        bind(now,host)
        try:
            return admit(now,need)
        except ValueError as exc:
            if pause is None or str(exc)!='cgroup reserve including packets':
                raise


def preflight(code,node,receipts,high,*,admission=None):
    row=graph()['nodes'][node]
    s=live(code)
    if admission is not None:
        require(root_for(admission)==code,'gate code')
        need=forecast()  # same seven-state envelope as admission.cpu
    elif row['stage']=='calibrate':
        need=forecast(0,0)
        need['shm']+=2*GIB
        windows_space(private(),12*GIB,gradient=True)
    elif row['stage']=='formal':
        need=forecast(5+int(row['start']==0),10,**high)
    else:
        need=forecast(2 if row['stage'] in ('smoke','legacy','disabled') else 0,
                      int(row['stage']=='history'),packets=row['stage']!='history')
    windows_space(private(),need['root'])
    gap=gaps(s,need)
    if any(gap.values()):
        require(gap['root'] and not (gap['shm'] or gap['data']),'non-root gap')
        from .rotation import HEADER_SHA,failed_cache_pin
        query='from scripts.pcss_phase9.rotation import current_candidates; import json; print(json.dumps(current_candidates()))'
        candidates=json.loads(remote(env(code)+f"{PY} -B -c '{query}'"))
        owners=candidates['accepted'] or [receipts['legacy_42']['id']]
        verified={k:verify_local(k) for k in owners}
        headers={k:failed_cache_pin(k) for k in candidates['failed']}
        ticket=f'B1_{time.time_ns()}'
        path=ROOT/'rotations'/ticket
        req=dict(ticket=ticket,protocol=PIN,node=node,maxima=high,cache=0,origin=s,verified=verified,headers=headers,compiler_cache=HEADER_SHA)
        if admission is not None:
            req['admission']=admission
        seal(private()/f'ledger/rotation/{ticket}.json',req)
        receipt(path.with_suffix('.json'),req)
        remote(env(code)+f'{PY} -B -m scripts.pcss_phase9.rotation {ticket}',timeout=600)
        end=readback(path/'END.json')
        seal(private()/f'ledger/rotation/{ticket}.end',end)
        if end['gaps']['root']>0 and verified:
            from .legacy_storage import windows_verify
            proof=windows_verify()
            ticket=f'LEGACY_{time.time_ns()}'
            path=ROOT/'rotations'/ticket
            req.update(ticket=ticket,historical=proof,windows_recovery=proof['pin'])
            require(read(OUT/'RECOVERY_01.json')['windows_receipt']==proof['pin'],'legacy restore anchor')
            again=live(code)
            if not any(gaps(again,need).values()):
                return need
            seal(private()/f'ledger/rotation/{ticket}.json',req)
            receipt(path.with_suffix('.json'),req)
            remote(env(code)+f'{PY} -B -m scripts.pcss_phase9.rotation {ticket}',timeout=900)
            end=readback(path/'END.json')
            seal(private()/f'ledger/rotation/{ticket}.end',end)
        require(not any(end['gaps'].values()),'remaining volume deficit '+str(end['gaps']))
    return need


def cpu_count():
    return sum(read(x)['reserved'] for x in (private()/'ledger/cpu').glob('*.json'))


def start(commit,gate,node,receipts):
    code=root_for(commit)
    g=private()/f'ledger/gate_{safe_id(gate)}.json'
    require(read(g)['source']==commit and read(g)['operations']==OPS_PIN and read(g)['start']==local_policy(),
            'gate version')
    permit=authorize_dispatch()
    from .authority import authority
    from .qualification import qualified
    observer=qualified()
    engineering=authority()
    suffix=f'{node}_{time.time_ns()}'
    row=graph()['nodes'][node]
    if row['stage']=='history':
        f=private()/f"history/{row['seed']}/E{row['end']:03}.pt"
        require(sha256(f)==read(f.parent/'reference.json')['states'][f.name],'historical binary identity')
        retry(lambda:upload(ROOT/'history'/str(row['seed'])/f.name,f.read_bytes()))
    high=maxima(receipts)
    need=preflight(code,node,receipts,high)
    host=read(g)['host']
    try:
        final_capacity(code,host,need)
    except ValueError as exc:
        if str(exc)!='cgroup reserve including packets' or row['stage'] not in ('formal','smoke','cold'):
            raise
        from .cache_advice import improve,gap
        result=improve(commit,node,host)
        if result['remaining'] and gap(live(code)):
            from .packet_retirement import release,SUPPLEMENT
            for source in ('smoke_S0_142',*SUPPLEMENT):
                former=read(private()/'ledger/holds'/(source+'.json'))['id']
                consumed=list((private()/'ledger/packet_retirement').glob('*/'+former+'_*.done'))
                if len(consumed)==20:
                    continue
                if not gap(live(code)):
                    break
                proof=release(commit,former)
                print('PREFETCH',proof,flush=True)
                if not proof['remaining']:
                    break
        final_capacity(code,host,need)
    args=dict(protocol=PIN,node=node,graph=digest(graph()),commit=commit,gate=gate,gate_sha=sha256(g),
              cpu=cpu_count(),id=suffix,observer=observer,engineering=engineering,operations=OPS_PIN,start=local_policy(),permit=permit,**{'max_'+k:v for k,v in high.items()})
    loc=private()/f'ledger/dispatch/{suffix}.json'
    seal(loc,args)
    dispatch=ROOT/'dispatch'/suffix
    retry(lambda:receipt(dispatch.with_suffix('.json'),args))
    # Never repeat the detached start command after an unknown SSH outcome.
    intent=loc.with_suffix('.launch')
    seal(intent,dict(request=sha256(loc),at=time.time()))
    cmd=env(code)+f'''test ! -e {ROOT}/jobs/{suffix}
set -o noclobber
nohup setsid {PY} -B -u -m scripts.pcss_phase9.supervise {suffix} </dev/null >{dispatch}.log 2>&1 &
printf '%s' "$!"'''
    pid=remote(cmd).decode().strip()
    require(pid.isdigit(),'supervisor startup')
    seal(loc.with_suffix('.pid'),dict(pid=pid,at=time.time()))
    return args


def probe(key):
    folder=ROOT/'jobs'/safe_id(key)
    d=ROOT/'dispatch'/key
    cmd=f'''if [ -f {folder}/CLOSE.json ]; then cat {folder}/CLOSE.json
elif [ -f {d}.error ]; then cat {d}.error
elif [ -f {folder}/HEARTBEAT.json ]; then
{PY} -I -B -S - <<'PY'
from pathlib import Path
import json,time
h=json.loads(Path("{folder}/HEARTBEAT.json").read_bytes())
p=Path("/proc/%s/stat"%h["pid"])
try:
 v=p.read_text().split()
 live=v[21]==h["birth"] and v[2] not in ("Z","X")
except FileNotFoundError:
 live=False
print(json.dumps(dict(heartbeat=h,alive=live,age=time.time()-h['at'])))
PY
else echo '{{"starting":true}}'; fi'''
    return json.loads(remote(cmd))


def follow(args):
    key=args['id']
    t=time.time()
    while True:
        status=retry(lambda:probe(key))
        latest(private()/'ledger/CURRENT.json',dict(job=key,at=time.time(),status=status))
        if 'ok' in status:
            require(status['ok'],'worker HOLD '+key)
            break
        require('trace' not in status,'supervision error '+str(status.get('trace','')))
        if 'heartbeat' in status:
            h=status['heartbeat']
            require(status['age']<180,'stale heartbeat, inspect supervisor before resuming '+key)
            if h.get('telemetry',{}).get('investigate_runtime'):
                notice=private()/'ledger/ops-v2/runtime_notice.json'
                if not notice.exists():
                    seal(notice,dict(job=key,seconds=h['telemetry']['gpu_seconds'],at=time.time(),
                                     action='check job throughput, duplicate work, resource pressure and stalls'))
                    print('RUNTIME_REVIEW',key,flush=True)
        if status.get('alive') is False:
            time.sleep(5)
            v=retry(lambda:probe(key))
            require(v.get('ok') or v.get('alive'),'lost worker, reconcile '+key)
        if status.get('starting'):
            require(time.time()-t<150,'unconfirmed dispatch, read server ledger '+key)
        if args['node']=='calibrate':
            from .cache import service
            if not retry(lambda:service(key)):
                time.sleep(3)
        else:
            time.sleep(10 if status.get('starting') else 30)
    return retry(lambda:accept(key))


def loop(commit,gate,until=None,*,resumed=False):
    root_for(commit)
    g=read(private()/f'ledger/gate_{safe_id(gate)}.json')
    require(g['source']==commit and g['operations']==OPS_PIN and g['pass_cpu'],'current admission')
    authorize_dispatch(resumed)
    log=private()/'ledger/dispatch'
    log.mkdir(exist_ok=True)
    windows_space(private())
    while True:
        complete=closed()
        from .gradient_hold import active_holds
        deferred=active_holds()
        pending=[read(p) for p in log.glob('*.json') if p.stem not in deferred.values() and
                 not p.with_suffix('.reconciled').exists() and
                 (read(p)['node'] not in complete or not p.with_suffix('.committed').exists())]
        require(len(pending)<=1,'unreconciled previous claims')
        holds=set(deferred)
        node=pending[0]['node'] if pending else next_node(complete,holds)
        # Give the interrupted suffix first use of its known-good checkpoint, preserving all graph edges.
        repair='formal_S1_142_050'
        if not pending and repair not in complete and repair not in holds and (
                any((private()/'ledger/releases').glob(repair+'_*.json')) and
                all(k in complete for k in graph()['nodes'][repair]['deps'])):
            node=repair
        if not node:
            require(len(complete)==len(graph()['nodes']),'independent tasks exhausted under HOLD')
            from .integrity import closed_study
            print('CLOSED_ALL',closed_study(),flush=True)
            return
        if not pending:
            args=start(commit,gate,node,complete)
        else:
            args=pending[0]
        print('FOLLOW',args['id'],flush=True)
        result=follow(args)
        seal(log/(args['id']+'.committed'),dict(receipt=digest(result)))
        print('ARCHIVED',result['id'],flush=True)
        if node==until:
            return


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('gate','run','probe'))
    parser.add_argument('key')
    parser.add_argument('--gate')
    parser.add_argument('--goal-resumed',action='store_true',help='Only after explicit user Goal Mode resumption')
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--until',choices=graph()['order'])
    args=parser.parse_args()
    if args.action=='gate':
        admit_cpu(args.key,args.attempt)
    elif args.action=='probe':
        print(probe(args.key))
    else:
        import msvcrt
        with (private()/'ledger/coordinator.lock').open('a+b') as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            loop(args.key,args.gate,args.until,resumed=args.goal_resumed)
