"""Windows CPU readback from sealed P7 archives. No CUDA or forward passes."""
from pathlib import Path
import os
import hashlib
import io
import json
import tarfile

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.checkpoint import state_hash
import torch

P7 = Path(os.environ['P7_ARCH'])
P8 = Path(os.environ['P8_ARCH'])
OUT = Path(__file__).resolve().parents[2]/'results/pcss_phase8/g0'
PARENTS = {'F01':('B02',170),'F02':('B02',170),'F03':('R01',175),'F04':('R01',175)}
COLD = (0,5,50,100,185,190,195,200)


def read(path):
    return json.loads(path.read_bytes())


def inspect(payload, receipt, start, epoch, prior):
    x = payload
    require(x['schema']=='PCSS_PHASE5_FULL_CHECKPOINT_V1' and x['bindings']==start['bindings']
            and x['epoch']==epoch==x['criterion']['updates'] and x['step']==21*epoch==x['ema']['updates']
            and x['role_state_sha256']==receipt['role_state_sha256']
            and digest(x['policy'])==receipt['policy_sha256']
            and digest(x['criterion'])==receipt['criterion_state_sha256']
            and state_hash(x)==receipt['payload_state_sha256']
            and state_hash(x['state'])==x['role_state_sha256']['MASTER']
            and state_hash(x['ema']['state'])==x['role_state_sha256']['EMA']
            and x['scheduler']['last_epoch']==epoch-1 and x['scaler']['scale']>0
            and len(x['rng']['cuda'])==1,'payload, roles or clocks')
    groups = x['optimizer']['param_groups']
    native = {}
    names = []
    updates = 21*(prior+epoch)
    for g,labels in zip(groups,x['optimizer_names'],strict=True):
        require(tuple(g['betas'])==(.9,.999) and g['eps']==1e-8,'optimizer')
        for label,index in zip(labels,g['params'],strict=True):
            names.append(label)
            state=x['optimizer']['state'].get(index)
            count = updates if label.startswith('model.') else 21*epoch
            if count:
                require(state is not None and state['step'].item()==count,'state counter')
                for key in ('exp_avg','exp_avg_sq'):
                    v=state[key]
                    require(v.shape==x['state'][label].shape and bool(v.isfinite().all()),'bad moment')
            else:
                require(state is None,'cold optimizer')
            if label.startswith('model.'):
                native[label]=state
    require(len(native)==442 and len(names)==len(set(names)),'native parameter map')
    base={k:v for k,v in x['state'].items() if k.startswith('model.')}
    return dict(epoch=epoch,step=21*epoch,absolute_step=updates,master=state_hash(base),
                moments=state_hash(native),checkpoint=receipt['sha256'],scale=x['scaler']['scale'])


def arm(task,h1):
    source=P7/task/'input01'
    start=read(source/'START.json')
    d=P7/'_packages'/(task.lower()+'-formal01')
    archive=d/'ARM.tar.gz'
    require(sha256(archive)==h1['archive'] and sha256(d/'REMOTE_INVENTORY.json')==h1['inventory'],'H1 lost')
    roster={r['member']:r for r in read(d/'REMOTE_INVENTORY.json')['members']}
    require(sha256(source/'START.json')==next(r['sha256'] for r in roster.values() if r['relative']=='START.json'),'START')
    prior=PARENTS.get(task,('',0))[1]
    keep=set(COLD if not prior else (0,5,50))
    keep.update(read(Path('results/pcss_phase7')/task.lower()/'formal01/ARCHIVE.json')['cpu_sample_epochs'])
    proofs={}
    with tarfile.open(archive,'r:gz') as tar:
        for obj in tar:
            row=roster[obj.name]
            if not obj.name.endswith('.pt'):
                continue
            rec=read((source/row['relative']).with_suffix('.receipt.json'))
            e=rec['epoch']
            require(row['relative']==rec['file']==f'checkpoints/E{e:03d}.pt' and e not in proofs,'PT name')
            raw=tar.extractfile(obj).read()
            require(hashlib.sha256(raw).hexdigest()==row['sha256']==rec['sha256'],'PT changed')
            payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            proof=inspect(payload,rec,start,e,prior)
            proofs[e]=proof
            if e in keep:
                dest=P8/'restore'/task/Path(row['relative']).name
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists():
                    with dest.open('xb') as f:
                        f.write(raw)
                require(sha256(dest)==row['sha256'],'independent restore')
            del raw,payload
    require(len(proofs)==h1['checkpoints'] and keep<=proofs.keys(),'incomplete states')
    return dict(retained=sorted(keep),proofs=[proofs[e] for e in sorted(proofs)])


def main():
    torch.set_num_threads(1)
    require(torch.__version__.split('+')[0]=='2.8.0' and not torch.cuda.is_initialized(),'CPU only')
    checks={}
    for t,h1 in read(OUT/'H1.json').items():
        path=P8/(t+'_H2.json')
        if not path.exists():
            write_json_exclusive(path,arm(t,h1))
        checks[t]=read(path)
        print('CPU readback',t,len(checks[t]['proofs']),flush=True)
    for t,(parent,e) in PARENTS.items():
        a=checks[parent]['proofs'][e//5]
        b=checks[t]['proofs'][0]
        require(a['epoch']==e and b['epoch']==0 and a['master']==b['master'] and a['moments']==b['moments']
                and b['scale']==1 and b['absolute_step']==21*e,'F50 inheritance mismatch')
    require(not torch.cuda.is_initialized(),'unexpected CUDA')
    write_json_exclusive(OUT/'H2.json',dict(status='PASS_CPU_STATE_READBACK',forward=0,
        tasks={t:dict(count=len(v['proofs']),retained=v['retained'],proof=sha256(P8/(t+'_H2.json')))
               for t,v in checks.items()},parents=PARENTS))


if __name__=='__main__':
    main()
