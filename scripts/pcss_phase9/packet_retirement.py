"""Conserve tmpfs only for a verified shortfall. Protect failure inputs, checkpoints and journals."""
import json
import os
from pathlib import Path
import re
import stat
import time
from .policy import ROOT,TMP,PIN,STO,GIB,OUT,PY,TRACK,private,digest,sha256,read,require,seal,safe_id,sync
from .resources import snapshot,bind,forecast
from .queue import graph


def gap(s,stage):
    require(stage in ('smoke','cold','formal'),'unapproved packet consumer')
    demand=forecast()['shm']
    return max(0,STO['shm_floor']*GIB+demand-s['shm'][0],STO['free_ram']*GIB+12*GIB+demand-s['available'])


def inspect_batch(f,record):
    st=f.lstat()
    require(f.resolve(strict=True)==f and stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==0 and
            st.st_dev==TMP.parent.stat().st_dev and st.st_size==record['bytes'] and
            f.name==record['file'] and sha256(f)==record['sha256'],'batch identity')
    again=f.lstat()
    def ids(s):
        return [record['sha256'],s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]
    require(ids(st)==ids(again),'batch changed')
    return ids(st)


SUPPLEMENT=('smoke_SP_42','smoke_P0_142','smoke_A0_142')


def generation(node):
    # The first group has a committed prefix. The second consists of disposable
    # prefetch files for already terminated Smoke workers. Never retire the failing input.
    owners={'formal_J0_142_025':('j0',4,105,0,21),
            'smoke_S0_42':('j0',4,104,0,20),'smoke_S1_42':('j0',4,104,0,20),
            'smoke_S0_142':('c0',5,105,1,21),'smoke_P0_42':('c2',3,63,1,21),
            'smoke_A0_42':('c2',3,63,1,21),'smoke_SP_42':('c2',3,63,1,21),
            'smoke_P0_142':('c2',0,0,1,21),'smoke_A0_142':('c2',0,0,1,21)}
    require(node in owners,'not a scoped owner')
    return owners[node]


def inspect_owner(key):
    owner=ROOT/'jobs'/safe_id(key)
    require(owner.resolve(strict=True)==owner and not (owner/'run/DONE.json').exists(),'not a failed job')
    c=read(owner/'CLAIM.json')
    end=read(owner/'CLOSE.json')
    require(not end['ok'] and c['id']==end['id']==key and c['protocol']==PIN and
            sha256(owner/'CLAIM.json')==end['claim'] and sha256(owner/'MANIFEST.json')==end['manifest'],
            'closed evidence')
    role,epoch,completed,lo,hi=generation(c['node'])
    require(c['stage']==('formal' if c['node']=='formal_J0_142_025' else 'smoke'),'eligible task')
    if c['node'] in SUPPLEMENT:
        fix=read(ROOT/'repairs'/(key+'.json'))
        ack=read(ROOT/'accepted'/(c['node']+'.json'))
        require(fix['close']==sha256(owner/'CLOSE.json') and fix['scope']['recheck']==completed+1 and
                ack['id']!=key and ack['node']==c['node'] and read(ROOT/'jobs'/safe_id(ack['id'])/'CLOSE.json')['ok'],
                'original rejection must have an accepted successor')
    repaired=c['stage']=='formal'
    if repaired:
        replacement=read(ROOT/'accepted/formal_J0_142_025.json')
        other=ROOT/'jobs'/safe_id(replacement['id'])
        require(read(other/'CLAIM.json')['repair']==key and replacement['close']==sha256(other/'CLOSE.json') and
                read(other/'CLOSE.json')['ok'],'replay not accepted')
    else:
        require('ValueError: domain joint L2 ' in (owner/'worker.log').read_text(errors='replace'),'fault changed')
    journal=owner/'run/steps.jsonl'
    require(sha256(journal)==read(owner/'MANIFEST.json')['run/steps.jsonl'][0],'unsealed updates')
    logs=[json.loads(t) for t in journal.read_bytes().splitlines()]
    require([q['step'] for q in logs]==list(range(1,completed+1)),'completed prefix')
    for q in logs:
        require(q['adamw_calls']==1 and q['amp_skips']==0,'uncommitted sample')
    catalog=TMP/key/role/'epoch_cache'
    folder,=catalog.glob(f'{epoch:06}_*')
    require(folder.resolve(strict=True)==folder and re.fullmatch(f'{epoch:06}_'+r'[0-9a-f]{32}',folder.name)
            and TMP.parent.is_mount() and TMP.resolve(strict=True)==TMP,'epoch directory scope')
    spec=read(folder/'spec.json')
    b=spec['bindings']['pilot']
    manifest=read(folder/'manifest.json')
    require(b['lease']==key and b['protocol']==PIN and b['seed']==c['seed'] and b['method']==c['arm']
            and b['arm_id']==role and spec['epoch']==manifest['epoch']==epoch and
            manifest['bindings']==digest(spec['bindings']) and len(manifest['packets'])==21
            and read(catalog/'_commits'/(folder.name+'.json'))=={'manifest_sha256':digest(manifest)},'packet lease')
    packets=manifest['packets']
    for i,rec in enumerate(packets):
        require(rec['file']==f'batch_{i:03}.packet','nonstandard member')
    eligible=packets[lo:hi]
    if not repaired:
        fault=completed-epoch*21
        require(fault in (0,20) and not lo<=fault<hi,'fault protection')
        inspect_batch(folder/packets[fault]['file'],packets[fault])
    base=dict(id=key,protocol=PIN,origin=c['resources'],claim=end['claim'],node=c['node'],
              close=sha256(owner/'CLOSE.json'),manifest=end['manifest'],generator=sha256(folder/'manifest.json'),
              folder=str(folder),records=eligible,consumed=[digest([t[k] for k in TRACK]) for t in logs[epoch*21:]])
    return base,folder


def remote_inventory(key):
    base,folder=inspect_owner(key)
    return dict(**base,index={q['file']:inspect_batch(folder/q['file'],q) for q in base['records']})


def admission_memory(deployment):
    """Mirror G1's actual imports before its snapshot. Never initialize CUDA or enter the data checks."""
    from .admission import cpu
    from tools.pcss_phase4.replay_packets import verify_replay
    from tools.pcss_phase4.initialize import verify_preseal
    from tools.pcss_phase2.packets import reference,pilot_packets
    import torch
    from .supervise import validate_sources
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized(),'CPU admission only')
    require(validate_sources()['commit']==deployment,'gate revision')
    first=ROOT/'admission'/(deployment[:12]+'_1')
    require(not (first/'PASS.json').exists() and
            (first/'stderr').read_text().rstrip().endswith('ValueError: cgroup reserve including packets'),
            'no admission rejection')
    require(not any((d/'PASS.json').exists() for d in first.parent.glob(deployment[:12]+'_*')),
            'admitted already')
    return snapshot()


def retire(request):
    import fcntl
    from .rotation import no_open, idle_owners
    from .supervise import validate_sources
    gate=(ROOT/'GPU.lock').open('a')
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(all((q/'CLOSE.json').exists() for q in (ROOT/'jobs').iterdir()),'open claim')
    require(validate_sources()['commit']==request['deployment'],'deployment pin')
    require(request['script']==_script_pin,'storage source drift')
    key=safe_id(request['id'])
    now=admission_memory(request['deployment']) if request.get('gate_retry') else snapshot()
    node=request['next_node']
    stage=graph()['nodes'][node]['stage']
    require(not (ROOT/'accepted'/(safe_id(node)+'.json')).exists() and request['protocol']==PIN and
            'A' in STO['allow'] and request['kind']=='A' and gap(now,stage)>0,'no shortage or old ticket')
    base,folder=inspect_owner(key)
    inv=request['inventory']
    bind(now,base['origin'])
    require(all(base[k]==inv[k] for k in base) and
            set(inv['index'])=={q['file'] for q in base['records']} and
            digest({k:v[:2] for k,v in inv['index'].items()})==request['readback'],'restored bytes')
    loc=ROOT/'packet_retirement'/safe_id(request['ticket'])
    loc.mkdir(parents=True,exist_ok=False)
    seal(loc/'BEFORE.json',dict(before=now,gap=gap(now,stage),request=request))
    done=[]
    for i,q in enumerate(base['records']):
        f=folder/q['file']
        ref=inv['index'][f.name]
        if not os.path.lexists(f):
            prior=list((ROOT/'packet_retirement').glob('*/'+key+f'_{i:03}.done'))
            require(len(prior)==1 and read(prior[0])['identity']==ref,'unexplained missing packet')
            continue
        s=snapshot()
        bind(s,now)
        require(s['gpu'][0]>=STO['min_gpu_mib'] and s['gpu'][2]==0,'worker active')
        if not gap(s,stage):
            break
        require(inspect_batch(f,q)==ref,'pinned identity')
        idle_owners([f])
        no_open({(ref[2],ref[3])})
        t=snapshot()
        bind(t,now)
        require(t['gpu'][0]>=STO['min_gpu_mib'] and t['gpu'][2]==0,'occupied GPU')
        if not gap(t,stage):
            break
        token=loc/(key+f'_{i:03}')
        require(inspect_batch(f,q)==ref,'before release')
        pin=seal(token.with_suffix('.intent'),dict(path=str(f),gap=gap(t,stage),identity=ref,when=time.time()))
        f.unlink()
        sync(folder)
        require(not os.path.lexists(f),'retirement')
        done.append(seal(token.with_suffix('.done'),dict(intent=pin,identity=ref,when=time.time())))
    after=snapshot()
    bind(after,now)
    seal(loc/'END.json',dict(after=after,gap=gap(after,stage),receipts=done))
    return {p.name:read(p) for p in sorted(loc.iterdir())}


def remote_action(deployment,name,args):
    from .link import remote
    from .coordinator import env,root_for
    import subprocess
    require(name in ('remote_inventory','retire','admission_memory'),'invalid action')
    script=Path(__file__).read_bytes()
    tracked=subprocess.check_output(['git','show','HEAD:scripts/pcss_phase9/packet_retirement.py'])
    require(tracked==script,'uncommitted maintenance code')
    command=env(root_for(deployment))+f"{PY} -B -"
    src=b'_script_pin='+repr(sha256(Path(__file__))).encode()+b'\n__package__="scripts.pcss_phase9"\n'+script+b'\nprint(json.dumps('+name.encode()+b'('+repr(args).encode()+b')))\n'
    return json.loads(remote(command,src,timeout=360))


def stage(deployment,key):
    from .archive import restore_package,read_index
    from .resources import windows_space
    from .link import remote
    from .gradient_hold import suspension
    key=safe_id(key)
    local=private()/'segments'/key
    doc=read(local/'FAILURE.json')
    require(doc['id']==key and doc['status']=='HOLD_EVIDENCE' and sha256(local/'CLOSE.json')==doc['close'] and
            sha256(local/'MANIFEST.json')==doc['manifest'] and
            read_index(local/'restored',read(local/'MANIFEST.json'))==doc['content'],'failure evidence')
    if doc['node']=='formal_J0_142_025':
        proof=read(OUT/'engineering/REPLAY_formal_J0_142_025.json')
        require(proof['fault']==sha256(local/'FAILURE.json') and proof['status']=='PASS_REPLAY_AUDIT','repaired')
    else:
        from .gradient_hold import released,evidence
        p=private()/'ledger/holds'/(safe_id(doc['node'])+'.json')
        require((read(p)==evidence(key,archival=True) if released(p) else suspension(p)==key),'quarantine')
    role,epoch,completed,lo,hi=generation(doc['node'])
    if doc['node'] in SUPPLEMENT:
        successor=read(private()/'accepted'/(doc['node']+'.json'))
        recovery=read(OUT/'engineering/N2_SMOKE.json')['tasks'][doc['node']]
        require(released(p) and recovery['prior_failure']==sha256(local/'FAILURE.json') and
                recovery['reproduced']==completed+1 and successor['id']!=key and
                successor['windows_index']==recovery['windows']['nodes'][0]['index'],'unverified replacement')
    pattern=str(TMP/key/role/'epoch_cache')+f'/{epoch:06}_'+r'[a-f0-9]{32}'
    home=private()/'packets'/key
    if not (home/'INDEX.json').exists():
        inv=remote_action(deployment,'remote_inventory',key)
        require(inv['close']==doc['close'] and inv['manifest']==doc['manifest'] and inv['id']==key and
                inv['protocol']==PIN and
                re.fullmatch(pattern,inv['folder']),'origin')
        seal(home/'INDEX.json',inv)
    inv=read(home/'INDEX.json')
    index=inv['index']
    expect=hi-lo
    require(inv['protocol']==PIN and inv['node']==doc['node'] and len(index)==expect and set(index)=={f'batch_{i:03}.packet' for i in range(lo,hi)} and
            inv['id']==key and inv['close']==doc['close'] and inv['manifest']==doc['manifest'] and
            re.fullmatch(pattern,inv['folder']),'exact batch list')
    dst=home/'restored'
    if not (home/'VERIFIED.json').exists():
        windows_space(private(),sum(x[1] for x in index.values()))
        for i in range(0,len(index),2):
            group={k:index[k] for k in sorted(index)[i:i+2]}
            require(sum(x[1] for x in group.values())<256*2**20,'chunk cap')
            if all((dst/k).is_file() for k in group):
                read_index(dst,group)
                continue
            from .coordinator import retry
            blob=retry(lambda:remote('cd '+inv['folder']+'; timeout 360 tar -cf - -- '+' '.join(group),timeout=420))
            restore_package(blob,dst,group)
            del blob
    pin=read_index(dst,index)
    proof=dict(id=key,manifest=sha256(home/'INDEX.json'),content=pin,bytes=sum(x[1] for x in index.values()))
    seal(home/'VERIFIED.json',proof)
    return proof


def release(deployment,key,*,gate_retry=False):
    from .coordinator import live,closed,root_for
    from .queue import next_node
    from .gradient_hold import suspension
    from .archive import read_index
    key=safe_id(key)
    proof=stage(deployment,key)
    home=private()/'packets'/key
    inv=read(home/'INDEX.json')
    from .gradient_hold import active_holds
    holds=active_holds()
    complete=closed()
    node=next_node(complete,holds)
    for path in (private()/'ledger/dispatch').glob('*.json'):
        require(path.stem in holds.values() or path.with_suffix('.committed').exists() or
                path.with_suffix('.reconciled').exists(),'active dispatch')
    require(node is not None and node not in complete,'no pending need')
    for _ in range(2):
        s=remote_action(deployment,'admission_memory',deployment) if gate_retry else live(root_for(deployment))
        bind(s,inv['origin'])
        require(gap(s,graph()['nodes'][node]['stage'])>0 and s['gpu'][0]>=STO['min_gpu_mib'] and s['gpu'][2]==0,
                'no idle deficit')
        time.sleep(3)
    ticket='A_'+str(time.time_ns())
    request=dict(protocol=PIN,kind='A',id=key,deployment=deployment,inventory=inv,next_node=node,
                 ticket=ticket,readback=proof['content'],gate_retry=gate_retry,script=sha256(Path(__file__)))
    loc=private()/'ledger/packet_retirement'/ticket
    seal(loc/'REQUEST.json',request)
    result=remote_action(deployment,'retire',request)
    require(result['BEFORE.json']['request']==request,'packet request differs')
    for name,doc in result.items():
        seal(loc/safe_id(name),doc)
    end=result['END.json']
    pins=[]
    amount=0
    for name in sorted(result):
        if name.endswith('.done'):
            ack=result[name]
            intent=loc/(name[:-5]+'.intent')
            data=read(intent)
            f=data['path'].split('/')[-1]
            require(data['gap']>0 and data['path']==inv['folder']+'/'+f and data['identity']==inv['index'][f]==ack['identity']
                    and sha256(intent)==ack['intent'],'packet receipt')
            amount+=ack['identity'][1]
            pins.append(sha256(loc/name))
    require(pins==end['receipts'] and read_index(home/'restored',inv['index'])==proof['content'],'final recovery')
    return dict(removed=len(pins),bytes=amount,prior=result['BEFORE.json']['gap'],remaining=end['gap'],
                ticket=ticket,request=sha256(loc/'REQUEST.json'),end=sha256(loc/'END.json'))
