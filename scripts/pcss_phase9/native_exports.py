"""Extract an inference-only PyTorch state from each predeclared endpoint on Windows."""
import os
from pathlib import Path
import time
from .policy import HEADS,PIN,private,read,sha256,require,seal,digest
from .study_index import CompletedStudy,PUBLIC,read_csv,csv_once
from .resources import windows_space
from .state import load,numeric


def extract(x,role):
    from tools.exp18.checkpoint import state_hash
    require(role in ('MASTER','EMA'),'weight role')
    params=[p for group in x['optimizer_names'] for p in group]
    src=x['state'] if role=='MASTER' else x['ema']['state']
    require(len(set(params))==len(params) and set(params)<=set(src) and
            all(k.startswith(('model.',*HEADS)) for k in src),'checkpoint namespace')
    tensors={k:t.detach().clone() for k,t in src.items() if k.startswith('model.')}
    names=[p for p in params if p.startswith('model.')]
    dfl='model.23.dfl.conv.weight'
    require(len(tensors)==561 and len(names)==291 and dfl in names and
            x['model_config']['scale']=='n' and x['model_config']['nc']==len(x['class_names'])==7,
            'native signature')
    counts={name:sum(src[p].numel() for p in params if p.startswith(prefix)) for name,prefix in zip(
        ('native','projection','decoder'),('model.',*HEADS),strict=True)}
    counts.update(frozen=tensors[dfl].numel(),native_tensors=len(tensors),train_total=sum(counts.values()))
    counts['trainable']=counts['train_total']-counts['frozen']
    topology=digest([[k,list(v.size()),str(v.dtype),k in names] for k,v in sorted(tensors.items())])
    out=dict(format='P9-YOLO11n-seg-native-1',names=x['class_names'],cfg=x['model_config'],
             state_dict=tensors,tensor_sha256=state_hash(tensors),topology=topology)
    return out,counts


def decode(path):
    import torch
    from tools.exp18.checkpoint import state_hash
    item=torch.load(path,map_location='cpu',weights_only=True)
    state=item['state_dict']
    require(item['format']=='P9-YOLO11n-seg-native-1' and len(state)==561 and
            all(k.startswith('model.') for k in state) and state_hash(state)==item['tensor_sha256'],
            'inference payload')
    return item


def strict_load(path,model):
    """Use an unwrapped native YOLO11n-seg with seven outputs from the pinned environment."""
    item=decode(path)
    model.load_state_dict(item['state_dict'],strict=True)
    model.names=dict(item['names'])
    return model.eval()


def store(path,item):
    from tools.exp18.checkpoint import state_hash
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(f'.{time.time_ns()}.part')
        with tmp.open('xb') as f:
            torch.save(item,f)
            f.flush()
            os.fsync(f.fileno())
        require(state_hash(decode(tmp))==state_hash(item),'backup roundtrip')
        tmp.rename(path)
    require(state_hash(decode(path))==state_hash(item),'independent native readback')
    return sha256(path)


def publish():
    study=CompletedStudy()
    book=read(PUBLIC/'METRICS.json')
    source=PUBLIC/'endpoints.csv'
    require(book['unblind']==study.pin and sha256(source)==book['files']['endpoints'],'endpoint source')
    home=private()/'native'
    windows_space(private(),48*13*2**20)
    rows=[]
    for r in read_csv(source):
        if r['method']=='legacy' or r['span'] not in ('best','last'):
            continue
        m,s,e,role=r['method'],int(r['seed']),int(r['epochs']),r['role']
        node=f'formal_{m}_{s}_{((e+24)//25)*25:03}'
        p=study.file(node,f'checkpoints/E{e:03}.pt')
        study.file(node,f'checkpoints/E{e:03}.json')
        record=study.file(node,f'val/{e:03}_{role}_STANDARD.json')
        x=load(p)
        val=read(record)
        num=numeric(x)
        require(val['checkpoint']==sha256(p)==study.arms[f'{m}_{s}']['states'][str(e)] and
                val['unchanged']['state']==num['state'] and val['unchanged']['ema']==num['ema'] and
                val['role']==role and x['epoch']==val['epoch']==e,'weight vs evaluator')
        item,counts=extract(x,role)
        file=f'{m}_{s}_{role}_E{e:03}.pt'
        sha=store(home/file,item)
        rows.append(dict(method=m,seed=s,span=r['span'],role=role,epoch=e,file=file,
                    checkpoint=sha256(p),val_receipt=sha256(record),native_sha256=sha,
                    tensor_sha256=item['tensor_sha256'],topology=item['topology'],**counts))
    require(len({(r['method'],r['seed'],r['role'],r['span']) for r in rows})==len(rows)==48
            and len({r['topology'] for r in rows})==1,'common graph / endpoint roster')
    pins={r['file']:r['native_sha256'] for r in rows}
    require(all(sha256(home/k)==v for k,v in pins.items()),'whole native index')
    local=seal(home/'INDEX.json',dict(protocol=PIN,unblind=study.pin,files=pins,rows=rows))
    return seal(PUBLIC/'NATIVE.json',dict(unblind=study.pin,verified_states=len(pins),private_index=local,
                endpoints=csv_once(PUBLIC/'native.csv',rows),bytes=sum((home/k).stat().st_size for k in pins)))


if __name__=='__main__':
    print(publish())
