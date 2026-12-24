"""Verify the U1040 incident and the blocked queue. Never create a retry or a completion receipt."""
from collections import Counter
import json
from .archive import read_index
from .coordinator import env,root_for,closed,cpu_count
from .engineering_evidence import ticket
from .gradient_hold import suspension,measure
from .integrity import segment,rows
from .link import remote
from .operations import local_root
from .policy import (PIN,OPS_PIN,OUT,PY,PLAN,TRACK,LIMITS,private,safe_id,read,require,
                     sha256,seal,digest,point)
from .queue import graph,next_node,budgets
from .recovery import schedule,lines,math_id,tags
from .state import load

BLOCK='formal_S1_142_050'
PARENT='formal_S1_142_025'
STATUS='HOLD_FORMAL_GRADIENT_L2'
INSPECT=r"""
import fcntl
from scripts.pcss_phase9.policy import *
from scripts.pcss_phase9.recovery import inspect
from scripts.pcss_phase9.supervise import account,validate_sources,server_dispatch,accepted
lock=(ROOT/'GPU.lock').open('r')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs=ROOT/'jobs'
x=read(jobs/key/'CLAIM.json')
server_dispatch(read(ROOT/'dispatch'/(key+'.json')))
require(validate_sources()['commit']==x['commit'] and not (ROOT/'repairs'/(key+'.json')).exists(),'source')
try:
    inspect(jobs/key)
except ValueError as err:
    require(str(err)=='unrecoverable diagnostic','unexpected recovery failure')
else:
    raise ValueError('automatic recovery unexpectedly possible')
used,run=account(cpu)
proof={p.stem:read(p) for p in (ROOT/'accepted').glob('*.json')}
for k,ack in proof.items():
    require(accepted(k)==ack['id'],'acceptance')
assertions=dict(used=used,receipts=digest(proof),closures={p.name:sha256(p/'CLOSE.json') for p in jobs.iterdir()},
                permit=sha256(ROOT/'GOAL_RESUMED.json'),protocol=PIN,operations=OPS_PIN,
                requests={p.stem:digest(read(p)) for p in (ROOT/'dispatch').glob('*.json')},
                recovery='unrecoverable diagnostic',supervised=run['gpu_seconds'])
print(json.dumps(assertions))
"""


def audit_prefix(base,claim):
    run=base/'run'
    charges=lines(run/'charges.jsonl')
    steps=lines(run/'steps.jsonl')
    require([v['tag'] for v in charges if v['kind']=='formal']==list(range(526,1040))
            and [v['tag'] for v in charges if v['kind']=='val']==tags(25,45)
            and [v['tag'] for v in charges if v['kind']=='diagnostics']==[1040]
            and len(charges)==531 and charges[-1]['kind']=='diagnostics'
            and all(r['observation'] is None for r in steps),'partial journal')
    try:
        schedule(claim,45,steps,charges)
    except ValueError as err:
        require(str(err)=='unrecoverable diagnostic','unexpected recovery failure')
    else:
        raise ValueError('accepted an unrecorded observation')
    parent=ticket(PARENT)
    prev=read(segment(parent)/'CLAIM.json')
    require(claim['previous']==parent['id'] and claim['math']==math_id() and
            all(prev[k]==claim[k] for k in ('weights','init','task','decision','math','commit')),'chain')
    seq=[*rows(parent),*steps]
    h,=[x for x in read(OUT/'HISTORY.json')['archives'] if x['seed']==142]
    ref=private()/'history/142/reference.json'
    require(sha256(ref)==h['reference_sha'] and len(seq)==1039 and
            [[r[k] for k in TRACK] for r in seq]==read(ref)['inputs'][:1039],'input trace')
    heads=0
    for u,r in enumerate(seq,1):
        anchors=r['contrast']['custom']['anchors']
        heads+=int(anchors>0)
        require(r['step']==u and r['ema_updates']==u and r['amp_skips']==0 and r['adamw_calls']==1 and
                r['lr']==point(u)['lr'] and r['head_updates']==[heads,0] and r['active']==[anchors>0,False]
                and not r['n_forward'] and r['spatial'] is None,'training clock')
    observed=[r['step'] for r in seq if r['observation'] is not None]
    require(observed==PLAN['observations'][:5] and not (run/'epoch_050.json').exists()
            and not (run/'checkpoints/E050.pt').exists() and not (run/'DONE.json').exists(),'boundary')
    for i in range(26,50):
        marker=read(run/f'epoch_{i:03}.json')
        require(marker['steps']==21 and marker['last']==21*i,'committed epoch')
    checks={}
    for i in (30,35,40,45):
        state=run/f'checkpoints/E{i:03}.pt'
        side=read(state.with_suffix('.json'))
        x=load(state)
        require(x['bindings']['run']==claim['id'] and x['bindings']['weights']==claim['weights']
                and x['step']==x['ema']['updates']==i*21 and x['scheduler']['last_epoch']==i-1
                and [x['ema']['projection_steps'],x['ema']['decoder_steps']]==seq[i*21-1]['head_updates']
                and side==read(run/f'epoch_{i:03}.json')['checkpoint'],'state')
        checks[str(i)]=side['sha']
        for tag in tags(i-5,i):
            doc=read(run/f'val/{tag}.json')
            require(doc['unchanged']==side['numeric'] and doc['checkpoint']==side['sha']
                    and doc['predictions']['sha']==sha256(run/f'val/{tag}.npz'),'prediction binding')
    guard=measure((base/'worker.log').read_text(encoding='utf8',errors='replace'))
    require(guard['failed']==['backbone','native'],'unexpected guard')
    relative={d:100*v/((guard['limit'][d]-1e-7)/.01) for d,v in guard['error'].items()}
    return dict(observed=observed,charged_observation=1040,failed_step_updated=False,completed_steps=len(seq),
                prior_segment=parent['windows_index'],sealed_checkpoints=checks,last_saved=45,
                last_epoch=49,uncheckpointed=1039-45*21,guard=guard,relative_percent=relative,
                failure=sha256(base.parent/'FAILURE.json'),charges=read(base.parent/'CLOSE.json')['charges'])


def snapshot():
    a=private()
    ledger=a/'ledger'
    plan=graph()
    require(plan==read(ledger/'ops-v2/queue_v3.json') and not (ledger/'UNBLIND.json').exists(),'study remains sealed')
    accepted=closed()
    holds={p.stem:suspension(p) for p in (ledger/'holds').glob('*.json')}
    # A prior launch was rejected by the supervisor before it created a job.
    candidates=list((ledger/'dispatch').glob(BLOCK+'_*.json'))
    for p in candidates:
        rejection=ledger/'rejections'/p.name
        if rejection.is_file():
            disposition=read(p.with_suffix('.reconciled'))
            require(disposition['sha']==sha256(rejection) and
                    disposition['action']=='rejected_unclaimed_capacity_check' and
                    not (a/'segments'/p.stem).exists(),'unexplained formal dispatch')
    path,=[p for p in candidates if not (ledger/'rejections'/p.name).exists()]
    key=safe_id(path.stem)
    base=a/'segments'/key/'restored'
    c=read(base/'CLAIM.json')
    require(c['node']==BLOCK and c['id']==key and not read(base.parent/'CLOSE.json')['ok'] and
            not (base.parent/'REPAIR.json').exists() and not path.with_suffix('.reconciled').exists() and
            not path.with_suffix('.committed').exists(),'failed formal disposition')
    hold=a/'ledger/incidents'/key
    prefix=audit_prefix(base,c)
    blocked=set(holds)|{BLOCK}
    awaiting=set(plan['nodes'])-set(accepted)-blocked
    require(len(accepted)==33 and len(holds)==9 and len(awaiting)==87 and
            next_node(accepted,set(holds))==BLOCK and next_node(accepted,blocked) is None
            and all(not set(plan['nodes'][k]['deps'])-accepted.keys() for k in blocked)
            and all(set(plan['nodes'][k]['deps'])-accepted.keys() for k in awaiting),'other work exists')
    cpu=cpu_count()
    counters=Counter(engineering=cpu)
    closures={}
    members=0
    nbytes=0
    seconds=0
    for end in sorted((a/'segments').glob('*/CLOSE.json')):
        d=end.parent
        log=read(end)
        proof=read(d/('VERIFIED.json' if log['ok'] else 'FAILURE.json'))
        inv=read(d/'MANIFEST.json')
        require(proof['id']==log['id']==d.name and log['manifest']==proof['manifest']==sha256(d/'MANIFEST.json')
                and log['claim']==sha256(d/'restored/CLAIM.json') and proof['close']==sha256(end)
                and proof['content']==read_index(d/'restored',inv)
                and Counter(r['kind'] for r in lines(d/'restored/run/charges.jsonl'))==log['charges'],'closed evidence')
        if log['ok']:
            require(segment(accepted[proof['node']])==d/'restored','acceptance')
        counters.update(log['charges'])
        members+=len(inv)
        nbytes+=sum(x[1] for x in inv.values())
        seconds+=log['seconds']
        closures[d.name]=sha256(end)
    calls=budgets(dict(counters),{})
    requests={p.stem:digest(read(p)) for p in (ledger/'dispatch').glob('*.json')}
    require(set(requests)-set(closures)=={p.stem for p in (ledger/'rejections').glob('*.json')}
            and set(closures)<=requests.keys(),'unexplained request')
    pending={p.stem for p in (ledger/'dispatch').glob('*.json')
             if not p.with_suffix('.committed').exists() and not p.with_suffix('.reconciled').exists()}
    require(pending=={key,*holds.values()},'unexpected pending job')
    expected=dict(used=calls,receipts=digest(accepted),closures=closures,requests=requests,protocol=PIN,
                  operations=OPS_PIN,permit=sha256(local_root()/'GOAL_RESUMED.json'),
                  recovery='unrecoverable diagnostic',supervised=seconds)
    if not (hold/'SERVER.json').exists():
        source=f'key={key!r}\ncpu={cpu!r}\n'+INSPECT
        server=json.loads(remote(env(root_for(c['commit']))+f'{PY} -B -',source.encode()))
        require(server==expected,'server and Windows ledgers differ')
        seal(hold/'SERVER.json',server)
    proof=read(hold/'SERVER.json')
    require(proof==expected,'private evidence')
    result=dict(protocol=PIN,operations=OPS_PIN,math=c['math'],weights=c['weights'],status=STATUS,
                recovery=proof['recovery'],node=BLOCK,incident=prefix,inputs=sha256(OUT/'engineering/FAULT_INPUTS.json'),
                server=sha256(hold/'SERVER.json'),accepted_by_stage=dict(Counter(plan['nodes'][k]['stage'] for k in accepted)),
                receipts=proof['receipts'],completed=sorted(p.stem for p in (a/'arms').glob('*.json')),
                accepted=len(accepted),holds=sorted(blocked),dependent=sorted(awaiting),independent=[],
                requests=len(requests),claims=len(closures),seconds=seconds,archived_members=members,
                archived_bytes=nbytes,used=calls,remaining={k:v-calls[k] for k,v in LIMITS.items()})
    seal(hold/'HOLD.json',result)
    return seal(OUT/'engineering/HOLD_U1040.json',result)


if __name__=='__main__':
    print(snapshot())
