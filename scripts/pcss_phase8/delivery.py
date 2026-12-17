"""Stream only the bound arm files. No temporary full archive on either AutoDL volume."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile

from tools.exp18.common import sha256,require,write_json_exclusive,digest
from scripts.pcss_phase6b.remote import ssh,remote
from .cache import budget
from .mirror import mirror
from .policy import ARMS,ROOT,GIB,arm_id,RULES
from .evaluate import save

BASE=Path(os.environ['P8_ARCH'])
PY='/root/p5env_y26_seed42_20261210/.venv/bin/python'
STATIC=('CLAIM.json','CLOSE.json','RESULT.json','events.jsonl','stdout','stderr','j0/POLICY.json',
        'j0/START.json','j0/DONE.json','j0/steps.jsonl','j0/epochs.jsonl','j0/run/s01/FINISHED.json',
        'j0/run/s01/in/POOL.json')


def layout(n,recovery=None,arm="j0"):
    require(n in (5,50,200),'arm horizon')
    names=list(STATIC)
    if recovery:
        require(re.fullmatch('[0-9]{2}',recovery),'recovery')
        names=[k.replace('run/s01/',f'run/recovery_{recovery}/') for k in names if k!='RESULT.json']
        names.append(f'j0/run/recovery_{recovery}/RECOVERY.json')
    if n==5:
        names.append('j0/RESUME.json')
    for e in range(0,n+1,5):
        names.extend(f'j0/checkpoints/E{e:03}.{ext}' for ext in ('receipt.json','pt'))
        if e:
            names.append(f'j0/val/epoch_{e:03}.json')
            for role in ('MASTER','EMA'):
                names.extend(f'j0/predictions/{e:03}_{role}.{ext}' for ext in ('json','npz'))
                names.extend(f'j0/val/{kind}_{e:03}_{role}_{mode}.json'
                    for mode in ('FIXED','STANDARD') for kind in ('begin','validation'))
    require(arm in ('j0','j1'),'arm path')
    if arm=='j1':
        require(n in (5,200),'contrastive horizon')
        names=[k.replace('j0/','j1/') for k in names]
        if n==200:
            names.extend(f'j1/gradient_{u:04}.json' for u in RULES['observe'])
    require(len(set(names))==len(names) and all(re.fullmatch('[a-zA-Z0-9_./]+',f)
            and '..' not in f and not f.startswith('/') for f in names),'allowlist')
    return sorted(names)


def inventory(job,n,recovery=None):
    arm=arm_id(job[:3])
    names=layout(n,recovery,arm)
    code=f"""
import os,json,stat,hashlib
from pathlib import Path
root=Path('{ROOT.as_posix()}')/'jobs'/{job!r}
assert root.resolve(strict=True)==root and (root/'CLOSE.json').is_file()
names={names!r}
items={{}}
for key in names:
    path=root/key
    s=path.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and path.resolve(strict=True)==path
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert path.lstat().st_ctime_ns==s.st_ctime_ns
    items[key]=[digest,s.st_size,s.st_dev,s.st_ino,s.st_ctime_ns,s.st_mtime_ns,s.st_mode]
for folder in ('checkpoints','val','predictions'):
    prefix='{arm}/'+folder+'/'
    assert sorted(prefix+p.name for p in (root/prefix).iterdir())==sorted(k for k in names if k.startswith(prefix))
print(json.dumps(items))
"""
    raw=remote(f"CUDA_VISIBLE_DEVICES='' {PY} -B -",code.encode())
    data=json.loads(raw)
    require(sorted(data)==names,'remote member set')
    return data


def unpack(archive,items,dest):
    count=0
    with gzip.open(archive,'rb') as stream:
        with tarfile.open(fileobj=stream,mode='r|') as tar:
            for entry in tar:
                key=entry.name
                require(entry.isfile() and key==sorted(items)[count] and entry.size==items[key][1],
                        'unexpected member')
                raw=tar.extractfile(entry).read()
                require(hashlib.sha256(raw).hexdigest()==items[key][0],'transfer mismatch '+key)
                if key.endswith(('.pt','.npz')):
                    with zipfile.ZipFile(io.BytesIO(raw)) as z:
                        require(z.testzip() is None and len(z.namelist())>0,'invalid binary')
                if dest:
                    p=dest/key
                    p.parent.mkdir(parents=True,exist_ok=True)
                    require(p.resolve().is_relative_to(dest.resolve()),'path escape')
                    if not p.exists():
                        with p.open('xb') as f:
                            f.write(raw)
                            f.flush()
                            os.fsync(f.fileno())
                    require(sha256(p)==items[key][0],'restore differs')
                count+=1
        require(not any(stream.read()),'unexpected trailing data')
    require(count==len(items),'member count')


def receive(job,n,items,dest):
    nominal=sum(x[1] for x in items.values())
    folder=dest.parent
    pin=folder/'TRANSFER.json'
    if pin.exists():
        meta=json.loads(pin.read_bytes())
        path=folder/meta['file']
        require(sha256(path)==meta['sha256'],'accepted archive changed')
        return path
    # Each interruption consumes a distinct attempt. Never replace a partial package.
    listing=' '.join(sorted(items))
    cmd=f"set -euo pipefail; cd {ROOT.as_posix()}/jobs/{job}; tar -cf - -- {listing} | gzip -1c"
    for i in range(1,5):
        path=folder/f'ARM{i:02}.tar.gz'
        if path.exists():
            continue
        budget(BASE,2*nominal+GIB)
        with path.open('xb') as out,(folder/f'transfer{i:02}.log').open('xb') as err:
            result=subprocess.run(ssh()+['bash --noprofile --norc -se'],input=(cmd+'\n').encode(),
                                  stdout=out,stderr=err)
            out.flush()
            os.fsync(out.fileno())
        if result.returncode:
            continue
        archive_hash=sha256(path)
        try:
            unpack(path,items,None)
        except (OSError,ValueError,EOFError,tarfile.TarError,zipfile.BadZipFile):
            write_json_exclusive(folder/f'BAD{i:02}.json',dict(sha256=archive_hash))
            require(len(list(folder.glob('BAD*.json')))<3,'hash recovery cap')
            continue
        write_json_exclusive(pin,dict(file=path.name,sha256=archive_hash,bytes=path.stat().st_size))
        return path
    raise RuntimeError('transfer attempts exhausted')


def verify(dest,n,t):
    import torch
    from tools.exp18.checkpoint import state_hash
    from .snapshots import hashes
    torch.set_num_threads(1)
    def read(name):
        return json.loads((dest/name).read_bytes())
    start,done=read('START.json'),read('DONE.json')
    require(start['p8_task']==t==done['task'] and start['seed']==done['seed']==ARMS[t]['seed']
            and done['effective_updates']==n*21 and done['val_passes']==4*(n//5)
            and done['amp_skips']==0 and done['TEST']==0 and done['status']=='TRAIN_COMPLETE'
            and done['start_sha256']==sha256(dest/'START.json')
            and done['steps_sha256']==sha256(dest/'steps.jsonl')
            and done['epochs_sha256']==sha256(dest/'epochs.jsonl')
            and done['policy_sha256']==digest(read('POLICY.json')),'closure')
    steps=[json.loads(x) for x in (dest/'steps.jsonl').read_bytes().splitlines()]
    require(len(steps)==n*21 and start['arm']==done['arm']==arm_id(t),'arm journal')
    if arm_id(t)=='j1':
        replay=BASE/'replay'/('replay42_02' if done['seed']==42 else 'replay142_01')
        ledger=[json.loads(x) for x in (replay/'BATCHES.jsonl').read_bytes().splitlines()]
        require(sha256(replay/'BATCHES.jsonl')==json.loads((replay/'DONE.json').read_bytes())['ledger'],
                'G2 ledger')
        counter=0
        for i,row in enumerate(steps,1):
            ref=ledger[i-1]
            counter+=int(ref['anchors']>0)
            require(row['step']==i and row['native_batch_sha256']==ref['native']
                    and row['trace_sha256']==ref['source'] and row['geometry']==ARMS[t]['aux']
                    and all(ref[k]==v for k,v in row['p8'].items()) and row['p8']['identity']==ref['identity']
                    and row['projection_updates']==counter and row['projection_active']==bool(ref['anchors'])
                    and row['loss_weights']['supcon']==start['p8_lambda']*min(1.,i/105),'supervision parity')
        if n==200:
            for u in RULES['observe']:
                g=read(f'gradient_{u:04}.json')
                require(g['step']==u and g['identity']==ledger[u-1]['identity']
                        and g['mode']==ARMS[t]['aux'],'sparse measurement')
    roles={}
    for e in range(0,n+1,5):
        side=read(f'checkpoints/E{e:03}.receipt.json')
        pt=dest/f'checkpoints/E{e:03}.pt'
        require(sha256(pt)==side['sha256'] and side['bytes']==pt.stat().st_size,'PT identity')
        d=torch.load(pt,map_location='cpu',weights_only=True)
        require(d['bindings']==start['bindings'] and d['epoch']==e and d['step']==e*21
                and d['role_state_sha256']==side['role_state_sha256']
                and state_hash(d['state'])==side['role_state_sha256']['MASTER']
                and state_hash(d['ema']['state'])==side['role_state_sha256']['EMA']
                and state_hash(d)==side['payload_state_sha256'] and d['ema']['updates']==e*21,
                'full payload')
        if e==5:
            require(hashes(d)==done['e005_fields'],'E005 fields')
        if arm_id(t)=='j1':
            active=sum(1 for row in steps[:e*21] if row['projection_active'])
            require(d['policy']['arm']=='j1' and d['policy']['supcon']==start['p8_lambda'] and
                    len(d['state'])==len([k for k in d['state'] if k.startswith('model.')])+4,
                    'auxiliary checkpoint')
            for names,g in zip(d['optimizer_names'],d['optimizer']['param_groups'],strict=True):
                for name,idx in zip(names,g['params'],strict=True):
                    expected=active if name.startswith('region_projection.') else e*21
                    slot=d['optimizer']['state'].get(idx)
                    require((slot is None and not expected) or
                            (slot and int(slot['step'])==expected),'native or projection clock')
        if t in ('A01','A02'):
            from .recover import inspect
            inspect(d,side,start,e,0)
        roles[str(e)]=side['role_state_sha256']
        del d
    require(not torch.cuda.is_initialized(),'CPU readback only')
    return dict(states=len(roles),roles=digest(roles),best={r:x['epoch'] for r,x in done['endpoint']['best'].items()})


def main(task,stage):
    require(task in ARMS and stage in ('smoke','formal'),'run')
    n=5 if stage=='smoke' else ARMS[task]['epochs']
    valid=(task+'_'+stage+'_',task+'_resume_') if stage=='formal' else (task+'_'+stage+'_',)
    closed,=[r['job'] for r in mirror()['rows'] if r['job'].startswith(valid) and r['status']=='PASS']
    recovery=closed[-2:] if '_resume_' in closed else None
    job=task+'_formal_01' if recovery else closed
    folder=BASE/'packages'/job
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'restored'
    before=inventory(job,n,recovery)
    save(folder/'MANIFEST.json',before)
    result=BASE/'ledger'/closed/'RESULT.json'
    require((recovery or before['RESULT.json'][0]==sha256(result)) and before[arm_id(task)+'/DONE.json'][0]==
            json.loads(result.read_bytes())['summary']['done'],'claim to data')
    archive=receive(job,n,before,dest)
    budget(BASE,sum(x[1] for k,x in before.items() if not (dest/k).exists())+GIB)
    unpack(archive,before,dest)
    proof=verify(dest/arm_id(task),n,task)
    require(inventory(job,n,recovery)==before,'source drift during archive')
    accepted=dict(job=job,closed=closed,status='VERIFIED',members=len(before),sha256=sha256(archive),
                  inventory=sha256(folder/'MANIFEST.json'),bytes=archive.stat().st_size,**proof)
    save(folder/'VERIFIED.json',accepted)
    require(json.loads((folder/'VERIFIED.json').read_bytes())==accepted,'archive readback')
    out=Path('results/pcss_phase8').absolute()/task/stage
    out.mkdir(parents=True,exist_ok=True)
    save(out/'ARCHIVE.json',accepted)
    print(accepted)


if __name__=='__main__':
    main(*sys.argv[1:])
