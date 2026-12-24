"""Immutable initial rejection. A later qualification permits retry, never PASS by amendment."""
from collections import Counter
import argparse
import ast
import json
import math
from .policy import PIN, ROOT, OUT, PLAN, CAL, require, read, sha256, safe_id, seal, private
from .archive import read_index
from .queue import graph
from .link import readback


def measure(text):
    marker='ValueError: domain joint L2 '
    require(text.rstrip().splitlines()[-1].startswith(marker),'unrecognized failure')
    errors,limits=ast.literal_eval(text.rstrip().splitlines()[-1][len(marker):])
    require(errors.keys()==limits.keys() and set(errors)>={'native','backbone','neck','p3','proto'}
            and all(math.isfinite(v) and v>=0 and limits[k]>0 for k,v in errors.items())
            and all(math.isfinite(v) for v in limits.values()),'incomplete L2 failure')
    failed=sorted(k for k,v in errors.items() if v>limits[k])
    require(failed,'no breached domain')
    return dict(error=errors,limit=limits,failed=failed,rule=CAL['reconstruction'])


def evidence(key,*,archival=False):
    key=safe_id(key)
    ledger=private()/'ledger'
    folder=private()/'segments'/key
    base=folder/'restored'
    dispatch=ledger/'dispatch'/(key+'.json')
    q=read(dispatch)
    c=read(base/'CLAIM.json')
    closed=read(folder/'CLOSE.json')
    failure=read(folder/'FAILURE.json')
    node=c['node']
    require(c['protocol']==q['protocol']==failure['protocol']==PIN and q['id']==c['id']==failure['id']
            ==closed['id']==key and q['node']==node==failure['node'] and q['commit']==c['commit'] and
            c['stage']==graph()['nodes'][node]['stage']=='smoke' and c['arm']!='J0','unsupported claim')
    require(not closed['ok'] and not (base/'run/DONE.json').exists() and failure['status']=='HOLD_EVIDENCE'
            and failure['manifest']==closed['manifest']==sha256(folder/'MANIFEST.json')
            and failure['close']==sha256(folder/'CLOSE.json') and closed['claim']==sha256(base/'CLAIM.json')
            and failure['content']==read_index(base,read(folder/'MANIFEST.json')),'failed archive')
    require(not dispatch.with_suffix('.committed').exists() and (archival or
            not dispatch.with_suffix('.reconciled').exists() and not (folder/'REPAIR.json').exists()
            and not (private()/'accepted'/(node+'.json')).exists()),
            'resolved or accepted')
    result=measure((base/'worker.log').read_text(encoding='utf8',errors='replace'))
    charges=[json.loads(b) for b in (base/'run/charges.jsonl').read_bytes().splitlines()]
    rows=[json.loads(b) for b in (base/'run/steps.jsonl').read_bytes().splitlines()]
    count=len(charges)
    require(dict(Counter(x['kind'] for x in charges))==closed['charges']==({'engineering':count} if count else {})
            and [x['tag'] for x in charges]==list(range(1,count+1))==[r['step'] for r in rows]
            and count+1 in PLAN['observations'] and all(r['amp_skips']==0 for r in rows),'last safe update')
    previous={}
    for r in rows:
        if r['observation']:
            p=r['observation']['reconstruction']
            previous[str(r['step'])]={k:v/p['limit'][k] for k,v in p['error'].items()}
    require(all(v<=1 for point in previous.values() for v in point.values()),'earlier failure')
    return dict(protocol=PIN,node=node,status='HOLD_GRADIENT_L2',id=key,dispatch=sha256(dispatch),
                claim=closed['claim'],failure=sha256(folder/'FAILURE.json'),manifest=closed['manifest'],
                close=sha256(folder/'CLOSE.json'),source=c['commit'],math=c['math'],weights=c['weights'],
                attempted=count+1,charged=closed['charges'],guard=result,previous_ratios=previous)


def hold(key):
    doc=evidence(key)
    require(readback(ROOT/'jobs'/key/'CLOSE.json')==read(private()/'segments'/key/'CLOSE.json'),
            'remote closure')
    node=doc['node']
    pin=seal(private()/'ledger/holds'/(node+'.json'),doc)
    public={k:v for k,v in doc.items() if k!='id'}
    return seal(OUT/'engineering'/('HOLD_'+node+'.json'),dict(**public,private_receipt=pin))


def suspension(p):
    record=read(p)
    require(record['status']=='HOLD_GRADIENT_L2' and record['node']==p.stem and
            record==evidence(record['id']),'suspended evidence changed')
    return record['id']


def released(path):
    from .qualification import REV
    previous=read(path)
    key=safe_id(previous['id'])
    record=private()/'ledger/releases'/(key+'.json')
    if not record.exists():
        return False
    flag=read(record)
    fix=private()/'segments'/key/'REPAIR.json'
    dispatch=private()/'ledger/dispatch'/(key+'.reconciled')
    require(flag['source']==sha256(path) and flag['id']==key and flag['observer']==REV and
            read(fix)['failure']==previous['failure'] and flag['repair']==sha256(fix)==read(dispatch)['sha']
            and flag['reconciled']==sha256(dispatch) and read(fix)['observer']==REV,'unsigned retry')
    return True


def active_holds():
    return {p.stem:suspension(p) for p in (private()/'ledger/holds').glob('*.json') if not released(p)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('key')
    print(hold(parser.parse_args().key))
