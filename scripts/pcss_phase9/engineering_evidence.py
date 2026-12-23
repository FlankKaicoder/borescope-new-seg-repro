"""Windows-only secondary checks. Reads closed training journals and seals no performance data."""
from collections import Counter
import argparse
import json
import statistics
from .policy import OUT, PIN, OPS_PIN, NUMERIC, TRACK, private, read, require, sha256, seal, digest, safe_id
from .operations import local_policy, local_root, resume_binding
from .archive import read_index, validate_counts
from .integrity import segment
from .queue import graph
from .state import load, numeric


def check(condition, reason, node):
    require(condition, node + ' ' + reason)


def ticket(node):
    path = private() / 'accepted' / (safe_id(node) + '.json')
    receipt = read(path)
    check(receipt['node'] == node and receipt['protocol'] == PIN, 'namespace', node)
    return receipt


def witness(node):
    run = segment(ticket(node)) / 'run'
    check(read(run / 'DONE.json')['witness'] == sha256(run / 'WITNESS.json'), 'witness', node)
    return read(run / 'WITNESS.json')


def data_lines(path):
    raw = path.read_bytes()
    require(raw.endswith(b'\n'), 'incomplete journal')
    return [json.loads(line) for line in raw.splitlines()]


def comparison(node, rows, reference, keys):
    check(len(rows) == len(reference) and all(a[k] == b[k] for a,b in zip(rows,reference,strict=True)
                                             for k in keys), 'step correspondence', node)


def verify_node(node, plan):
    ack = ticket(node)
    restored = segment(ack)
    folder = restored.parent
    inventory = read(folder / 'MANIFEST.json')
    v = read(folder / 'VERIFIED.json')
    close = read(folder / 'CLOSE.json')
    c = read(restored / 'CLAIM.json')
    run = restored / 'run'
    done = read(run / 'DONE.json')
    expected = plan['nodes'][node]
    check(close['ok'] and c['node'] == node and c['id'] == ack['id'] == close['id'] == done['id']
          and c['protocol'] == done['protocol'] == PIN and c['operations'] == OPS_PIN
          and c['policy_start'] == local_policy() and c['permit'] == sha256(local_root()/'GOAL_RESUMED.json')
          and all(c[k] == val for k,val in expected.items() if k != 'reserve'), 'sealed identity', node)
    check(v['content'] == read_index(restored, inventory)
          and close['manifest'] == v['manifest'] == ack['manifest']
          and close['claim'] == done['claim'] == sha256(restored/'CLAIM.json')
          and done['charges'] == sha256(run/'charges.jsonl'), 'member digests', node)
    charges = Counter(row['kind'] for row in data_lines(run / 'charges.jsonl'))
    check(dict(charges) == done['counts'] == close['charges'], 'measured charges', node)
    validate_counts(c, dict(charges))
    for k in expected['deps']:
        prior = ticket(k)
        if k == expected['previous_key']:
            check(c['previous'] == prior['id'], 'parent', node)
        if k == expected['compare_key']:
            check(c['compare'] == prior['id'], 'reference', node)
    result = dict(node=node, source=c['commit'], gate=c['gate'], claim=close['claim'],
                  index=ack['windows_index'], close=ack['close'], content=v['content'], members=v['members'],
                  bytes=v['bytes'], seconds=close['seconds'], charged=dict(charges),
                  checkpoints=len(v.get('states',{})), prediction_files=len(v.get('predictions',{})))
    stage = c['stage']
    if stage in ('calibrate','history'):
        if stage == 'history':
            check(result['prediction_files']==1 and charges == {'history_val':1}, 'history budget', node)
        else:
            check(ack['decision']==done['decision']==sha256(run/'LAMBDA.json'), 'calibration identity', node)
            result['decision']=ack['decision']
        return result
    seed = c['seed']
    rec, = [r for r in read(OUT/'HISTORY.json')['archives'] if r['seed']==seed]
    path = private()/f'history/{seed}/reference.json'
    check(sha256(path)==rec['reference_sha'], 'original reference hash', node)
    ref = read(path)
    rows = data_lines(run/'steps.jsonl')
    start = c['start']*21
    n = 525 if stage=='formal' else expected['reserve']['engineering']
    inp = [[r[k] for k in TRACK] for r in rows]
    check(len(rows)==n and inp==ref['inputs'][start:start+n] and
          all(r['adamw_calls']==1 and r['amp_skips']==0 and r['ema_updates']==r['step'] for r in rows),
          'input, AMP or EMA clock', node)
    w = witness(node)
    if stage=='legacy':
        comparison(node,rows,ref['numerical'][:105],NUMERIC)
        historical=read(OUT/'NUMERIC.json')['history'][str(seed)]
        for e in (0,5):
            x=load(run/f'checkpoints/E{e:03}.pt')
            check(numeric(x,old=True)==historical[str(e)], 'legacy state', node)
            if e==5:
                check(numeric(x)==w['105'], 'legacy U105', node)
        result['historical_full_state']=[0,5]
    elif stage=='disabled':
        refw=witness(c['compare_key'])
        comparison(node,rows,refw['rows'][:105],NUMERIC)
        check(w['native105']==refw['native105'] and all(not any(r['active']) for r in rows),
              'inactive heads',node)
    elif stage=='smoke' or stage=='cold' or (stage=='formal' and not start):
        refw=w if stage=='smoke' else witness(c['compare_key'])
        check(len(refw['rows'])==106 and w['106']==refw['106'] and w['native106']==refw['native106'],
              'U106 state', node)
        observed = rows[:1 if stage=='cold' else 106]
        target = refw['rows'][105:] if stage=='cold' else refw['rows']
        comparison(node,observed,target,target[0].keys())
        if stage!='cold':
            check(read(run/'checkpoints/E005.json')['numeric']==w['105']==refw['105'], 'E005', node)
    result.update(updates=n,first_step=rows[0]['step'],last_step=rows[-1]['step'],input_sha256=digest(inp),
                  witness=done['witness'],amp_skips=0,peak_allocated=max(r['peak_allocated'] for r in rows),
                  peak_reserved=max(r['peak_reserved'] for r in rows),
                  median_update_seconds=statistics.median(r['seconds'] for r in rows),
                  update_seconds=sum(r['seconds'] for r in rows))
    return result


def collect(nodes):
    plan=graph()
    require(nodes and len(nodes)==len(set(nodes)) and set(nodes)<=plan['nodes'].keys(),'unique nodes')
    require(read(local_root()/'GOAL_RESUMED.json')==resume_binding(local_policy()),'permit')
    out=[verify_node(node,plan) for node in nodes]
    totals=Counter()
    for row in out:
        totals.update(row['charged'])
    return dict(protocol=PIN,operations=OPS_PIN,queue=digest(plan),status='PASS_WINDOWS_RECHECK',
                nodes=out,charges=dict(totals),members=sum(row['members'] for row in out),
                bytes=sum(row['bytes'] for row in out),seconds=sum(row['seconds'] for row in out))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('nodes',nargs='+',choices=graph()['order'])
    parser.add_argument('--publish')
    args=parser.parse_args()
    doc=collect(args.nodes)
    if args.publish:
        print(seal(OUT/'engineering'/(safe_id(args.publish)+'.json'),doc))
    print(doc['status'],len(doc['nodes']),doc['charges'],doc['members'],doc['bytes'],doc['seconds'])
