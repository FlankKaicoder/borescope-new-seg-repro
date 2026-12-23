"""Offline TRAIN-only G5 receipt. No model, gradients, optimizer steps or validation inputs."""
from collections import Counter
from .policy import OUT, PIN, CAL, private, require, digest, read, seal, sha256
from .engineering_evidence import ticket, verify_node
from .integrity import segment
from .queue import graph
from .calibration import select, decide, projections
from .archive import read_index
from .cache import safe_cache


def check_cache(r,root,info):
    idx=read(r/'CACHE.json')
    require(sha256(r/'CACHE.json')==info['cache_manifest'] and
            len(idx)==2*info['combinations'] and sum(x['bytes'] for x in idx.values())==info['bytes'],
            'G5 manifest')
    got=Counter()
    sent=Counter()
    sizes=[]
    for n in range(1,info['packets']+1):
        name=f'{n:04}'
        source=r/'exchange'/(name+'.json')
        request=read(source)
        ack=r/'exchange'/(name+'.ack')
        receipt=read(ack)
        original=read(r/'exchange'/(name+'.intent'))
        finished=read(r/'exchange'/(name+'.closed'))
        items=request['items']
        require(request==read(root/source.name) and request['protocol']==PIN and request['request']==name
                and receipt==read(root/ack.name)==read(root/(name+'.prepared')) and
                receipt['request_sha']==sha256(source) and receipt['verified']==digest(items)
                and sha256(ack)==original['ack']==finished['ack'] and set(original['names'])==items.keys(),
                'cache exchange chain')
        require(0<len(items)<=4 and request['bytes']==sum(v['bytes'] for v in items.values())<=300*2**20
                and request['kind'] in ('put','get'),'bounded transfer')
        for k,v in items.items():
            require(v==idx[safe_cache(k)]==read(root/'index'/(k+'.json')),'cache index')
        entries={k+'.pt':[v['sha'],v['bytes']] for k,v in items.items()}
        require(receipt['restore']==digest(entries),'cache member pins')
        (sent if request['kind']=='put' else got).update(items.keys())
        sizes.append(request['bytes'])
    require(sent==Counter(idx.keys()) and got==Counter({k:int(k.startswith('g_'))+info['trial'] for k in idx}),
            'gradient transfer multiplicity')
    index={k+'.pt':[v['sha'],v['bytes']] for k,v in idx.items()}
    content=read_index(root/'restored',index)
    return dict(entries=len(idx),receipts=len(sizes),bytes=info['bytes'],largest_block=max(sizes),
                return_count=sum(got.values()),transferred=sum(sizes),content=content)


def check():
    checked=verify_node('calibrate',graph())
    q=ticket('calibrate')
    r=segment(q)/'run'
    info=read(r/'LAMBDA.json')
    require(checked['decision']==sha256(r/'LAMBDA.json') and info['status']=='PASS','G5 signature')
    choices={}
    grid=read(r/'FROZEN.json')
    support=[]
    for seed in CAL['seeds']:
        for epoch in CAL['states']:
            f=read(r/f'eligibility_{seed}_{epoch:03}/FROZEN.json')
            x=grid[f'{seed}_{epoch}']
            plan=select(f['population'],epoch)
            require(plan==f['plan']==x['plan'] and x['state']==f['state']==
                    read(private()/f'arms/J0_{seed}.json')['states'][str(epoch)],'training states and selection')
            choices[seed,epoch]=plan
            support.append(dict(seed=seed,epoch=epoch,common=len(plan['intersection']),chosen=len(plan['selected'])))
    initial=read(r/'INITIAL.json')
    for i in range(info['trial']+1):
        t=read(r/f'VIRTUAL_{i}.json')
        records=t['records']
        require(initial==decide(choices,records) and projections(choices,records,i)==t['decision']
                and t['decision']['status']==('PASS' if i==info['trial'] else 'HALVE_ONCE') and
                t['weights']==[v/2**i for v in initial['weights']],'frozen decision')
    require(info['weights']==t['weights'] and len(records)==info['combinations'] and
            info['virtual']==(6+5*info['trial'])*len(records),'call counts')
    keys={(x['seed'],x['epoch']) for x in records if x['reconstruction']}
    require(keys==choices.keys() and all(len(x['topology'])==5 for x in records),'gradient proof')
    for x in records:
        proof=x['reconstruction']
        if proof:
            require(all(v<=proof['limit'][k] for k,v in proof['error'].items()),'joint domain L2')
    cache=check_cache(r,private()/'gradients'/q['id'],info)
    factors={k:{name:initial[k][name] for name in ('R','Q','cap')} for k in ('S','P','joint')}
    return dict(protocol=PIN,status='PASS_TRAIN_ONLY_G5',decision=q['decision'],source=info['source'],
                math=info['math'],weights=info['weights'],initial=info['initial'],scale=initial['scale'],
                halvings=info['trial'],combinations=len(records),virtual=info['virtual'],support=support,
                projection_cells=len(t['decision']['details']),gradient_topologies=5,checked_states=len(keys),
                connected_max_bytes=max(sum(x['bytes'].values()) for x in records),
                limiting=factors,cache=cache)


if __name__=='__main__':
    proof=check()
    print(seal(OUT/'engineering/G5_DECISION.json',proof),proof['status'],proof['cache'])
