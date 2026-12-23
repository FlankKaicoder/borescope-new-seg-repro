"""Verify both sides of a closed formal replay using only Windows evidence."""
from collections import Counter
import argparse
from .policy import OUT, PIN, private, read, require, sha256, seal, digest, safe_id
from .integrity import segment
from .archive import read_index
from .engineering_evidence import ticket, data_lines, verify_node, witness
from .queue import graph
from .recovery import schedule
from .training import row_common


def verify(node):
    plan=graph()
    entry=plan['nodes'][safe_id(node)]
    require(entry['stage']=='formal','formal task only')
    audit=verify_node(node,plan)
    working=segment(ticket(node))
    claim=read(working/'CLAIM.json')
    old=private()/'segments'/safe_id(claim['repair'])
    root=old/'restored'
    failure=read(old/'FAILURE.json')
    closed=read(old/'CLOSE.json')
    first=read(root/'CLAIM.json')
    fix=read(old/'REPAIR.json')
    require(not closed['ok'] and failure['status']=='HOLD_EVIDENCE' and
            first['id']==failure['id']==closed['id']==fix['id']==claim['repair'] and
            first['node']==failure['node']==claim['node']==node and not first.get('repair') and
            closed['claim']==sha256(root/'CLAIM.json') and
            fix['close']==failure['close']==claim['history_close']==sha256(old/'CLOSE.json') and
            fix['manifest']==failure['manifest']==closed['manifest']==sha256(old/'MANIFEST.json') and
            fix['failure']==sha256(old/'FAILURE.json') and fix['commit']==claim['commit'] and
            first['math']==claim['math'] and first['protocol']==claim['protocol']==fix['protocol']==PIN and
            first['permit']==claim['permit'] and first['init']==claim['init'],'lineage')
    require(read_index(root,read(old/'MANIFEST.json'))==failure['content'],'prior member recheck')
    dispatch=private()/'ledger/dispatch'
    require(read(dispatch/(first['id']+'.reconciled'))['sha']==sha256(old/'REPAIR.json') and
            read(dispatch/(claim['id']+'.committed'))['receipt']==digest(ticket(node)),'dispatch receipts')
    oldlog=data_lines(root/'run/steps.jsonl')
    newlog=data_lines(working/'run/steps.jsonl')
    bills=data_lines(root/'run/charges.jsonl')
    expected=schedule(first,claim['resume_epoch'],oldlog,bills)
    require(all(claim[k]==v for k,v in expected.items()) and
            Counter(q['kind'] for q in bills)==closed['charges'],'recovery plan')
    require(len(newlog)==525 and all(row_common(a)==row_common(b) and a['observation']==b['observation']
            for a,b in zip(oldlog,newlog[:len(oldlog)],strict=True)),'replayed update changed')
    calls=Counter(closed['charges'])+Counter(audit['charged'])
    expected_calls=Counter(entry['reserve'])+Counter({k:v for k,v in expected['reserve'].items()
                                                      if k in ('replay','repair_val')})
    require(calls==expected_calls,'physical or nominal charge drift')
    require(all(sha256(root/'run'/k)==pin==sha256(working/'run'/k) for k,pin in claim['reuse'].items()),
            'closed prefix mutation')
    common=[]
    for f in sorted((root/'run/checkpoints').glob('E*.json')):
        current=working/'run/checkpoints'/f.name
        require(read(current)['numeric']==read(f)['numeric'],'original numeric checkpoint drift')
        common.append(f.stem)
    extra={}
    if node=='formal_J0_142_025' and 'SCM_RIGHTS' in fix['cause']:
        incident=private()/'ledger/incidents'/first['id']
        refs=read(incident/'prestop.json')
        probe=read(incident/'linux.json')
        require(refs['addresses']==[108,108] and probe['probe']['math']==claim['math'] and
                probe['probe']['transfers']==2 and all(sha256(root/n)==s for n,s in refs['sha'].items()) and
                read(incident/'stop.json')['verified']==refs['verified'],'IPC fault evidence')
        require(len(oldlog)==105 and common==['E000','E005'] and expected['repeat_val']==['005_MASTER_STANDARD']
                and not list((root/'run/val').glob('*.npz')),'interruption')
        require(witness(node)['106']==witness('smoke_J0_142')['106']==witness('cold_J0_142')['106'],
                'formal after validation against smoke and cold')
        extra=dict(previous_bytes=108,queue_max_bytes=probe['probe']['max_length'],
                   tested_bytes=probe['probe']['probe_length'],fd_transfers=2,
                   post_val_U106=True,probe=sha256(incident/'linux.json'))
    return dict(status='PASS_REPLAY_AUDIT',protocol=PIN,node=node,math=claim['math'],initial=first['commit'],
                source=claim['commit'],before=closed['charges'],after=audit['charged'],physical=dict(calls),
                nominal=entry['reserve'],restart=expected,prior_seconds=closed['seconds'],fault=fix['failure'],
                repair=sha256(old/'REPAIR.json'),repeated_rows_matched=len(oldlog),
                matched_checkpoints=common,accepted_index=audit['index'],**extra)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('node')
    name=safe_id(parser.parse_args().node)
    report=verify(name)
    print(report['status'],report['physical'],seal(OUT/'engineering'/('REPLAY_'+name+'.json'),report))
