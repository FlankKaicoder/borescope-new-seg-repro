"""Cross-check only the scheduled engineering observations. Does not inspect VAL or formal metrics."""
from collections import Counter
import math
from .policy import OUT, SOURCE, ARMS, PIN, PLAN, CAL, LIMITS, require, read, seal, sha256, private
from .engineering_evidence import verify_node, data_lines, ticket
from .queue import graph
from .integrity import segment
from .gradient_hold import suspension
from .state import load
from .study_index import csv_once
from .coordinator import cpu_count


def detail(task,u,errors,limits,failure):
    atol,rtol=CAL['reconstruction']
    require((atol,rtol)==(1.e-7,.01) and set(errors)==set(limits),'L2 reference')
    for d in sorted(errors):
        bound=limits[d]
        value=errors[d]
        total=(bound-atol)/rtol
        require(0<=value<math.inf and 0<=total<math.inf,'non-finite domain')
        yield dict(task=task,u=u,domain=d,stopped_before_update=failure,error_L2=value,
                   limit_L2=bound,error_over_limit=value/bound,component_strength=total,
                   relative_percent=100*value/total if total else None,exceeded=value>bound)


def check_bounds(row,weights):
    obs=row['observation']
    # An independent recomputation of the bound from the logged unweighted VJP norms.
    ratios=obs['ratios']
    modes=[m for m in ratios if m!='joint']
    if not modes:
        return 0
    base=ratios[modes[0]]['y']
    require(all(base==ratios[m]['y'] for m in modes),'native reference mismatch')
    for d,b in obs['reconstruction']['limit'].items():
        total=base.get(d,0.)
        for m in modes:
            total+=weights[0 if m.startswith('S') else 1]*ratios[m]['aux'].get(d,0.)
        require(math.isclose(b,1.e-7+.01*total,rel_tol=1e-12,abs_tol=1e-14),'domain bound replay')
    return 1


def inspect(task,plan,info):
    root=private()
    node='smoke_'+task
    lock=root/'ledger/holds'/(node+'.json')
    stop=None
    if lock.exists():
        owner=suspension(lock)
        stop=read(lock)
        home=root/'segments'/owner/'restored'
        require(not (root/f'accepted/cold_{task}.json').exists() and
                not (root/f'accepted/formal_{task}_025.json').exists(),'held tasks have downstream receipts')
        status='HOLD'
        charged=stop['charged'].get('engineering',0)
        cause=stop['attempted']
    else:
        home=segment(ticket(node))
        smoke,cold=[verify_node(k,plan) for k in (node,'cold_'+task)]
        status='PASS'
        charged=smoke['charged']['engineering']+cold['charged']['engineering']
        cause=None
    c=read(home/'CLAIM.json')
    require(c['math']==info['math'] and c['weights']==info['weights'] and c['task']==task,'changed loss or recipe')
    run=home/'run'
    journal=run/'steps.jsonl'
    steps=[] if cause==1 and journal.stat().st_size==0 else data_lines(journal)
    require(len(steps)==(cause-1 if stop else 106),'step range')
    checks=[r for r in steps if r['observation']]
    records=[]
    independent=0
    for r in checks:
        x=r['observation']['reconstruction']
        independent+=check_bounds(r,c['weights'])
        records.extend(detail(task,r['step'],x['error'],x['limit'],False))
    require(not any(x['exceeded'] for x in records),'accepted breach')
    if stop:
        x=stop['guard']
        records.extend(detail(task,cause,x['error'],x['limit'],True))
        require(sorted(r['domain'] for r in records if r['exceeded'])==x['failed'],'breach report')
    selected=sorted({r['u'] for r in records})
    require(selected==[u for u in PLAN['observations'] if u<=(cause or 106)],'sparse evidence')
    p=run/'checkpoints/E005.pt'
    require(p.exists()==(len(steps)>=105),'checkpoint alignment')
    if p.is_file():
        x=load(p)
        require(x['step']==105 and x['bindings']['run']==c['id'] and x['bindings']['weights']==c['weights'] and
                x['ema']['updates']==105 and x['scheduler']['last_epoch']==4,'E005 restore')
    peaks={r['domain']:r['relative_percent'] for r in records if r['u']==selected[-1]}
    return dict(task=task,status=status,charged=charged,last=selected[-1],checked=len(selected),
                verified_bounds=independent,checkpoint_e005=p.is_file(),cause=cause,terminal=peaks,
                failed=stop['guard']['failed'] if stop else [],claim=sha256(home/'CLAIM.json')),records


def audit():
    plan=graph()
    info=read(OUT/'engineering/G5_DECISION.json')
    require(info['decision']==ticket('calibrate')['decision'],'calibration identity')
    summary=[]
    records=[]
    for task in ARMS[2:]:
        line,d=inspect(task,plan,info)
        summary.append(line)
        records.extend(d)
    pins=csv_once(OUT/'engineering/SMOKE_L2.csv',records)
    passed=[d['task'] for d in summary if d['status']=='PASS']
    held=[d['task'] for d in summary if d['status']=='HOLD']
    used=Counter(engineering=cpu_count())
    for f in (private()/'segments').glob('*/CLOSE.json'):
        c=read(f.parent/'restored/CLAIM.json')
        if c['stage'] not in ('legacy','smoke','cold','disabled'):
            continue
        used.update(read(f)['charges'])
    return seal(OUT/'engineering/SMOKE_L2.json',dict(protocol=PIN,math=info['math'],cache=info['decision'],
        accepted=passed,held=held,observations=summary,domains=pins,weights=info['weights'],
        engineering=used['engineering'],remaining=LIMITS['engineering']-used['engineering'],
        full_repeats_cost=len(held)*107,nominal_fresh_cost_not_authorized=True))


if __name__=='__main__':
    print(audit())
