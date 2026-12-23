"""Source, resource, CPU initialization and replay seals, zero optimizer calls."""
import json
import os
from pathlib import Path
import sys
import time
from .policy import (ROOT,SOURCE,OUT,TMP,PIN,REPLAY,INIT,ARMS,MATRIX,GIB,HOST,require,read,seal,digest,sha256,check)
from .resources import snapshot,bind,admit,forecast
from .state import profile,build
from .packets import manifest
from .operations import OPS_PIN,server_policy


def dataset():
    # Read only explicitly pinned TRAIN assets and the signed VAL membership.
    from tools.exp18 import data
    from tools.pcss_v04.train_packets import _train_index
    from tools.pcss_phase2.run import approved_val
    from tools.exp18.formal_v2_outputs import frozen_val_labels
    from tools.exp18.formal_preflight import VAL_FILES_SHA
    cfg=data.load_runtime_config()
    idx=_train_index()
    root=Path(cfg['release'])/'dataset'
    checked={}
    def verify(path,pin):
        require(path.is_absolute() and path.resolve(strict=True)==path and
                not set(t.casefold() for t in path.parts)&{'test','test_split','test_restored'} and
                not path.is_relative_to('/root/autodl-tmp/损伤训练数据集'),'materialized files only')
        if path not in checked:
            checked[path]=sha256(path)
        require(checked[path]==pin,'frozen member identity')
    for r in idx.train.values():
        require(r['split']=='train','TRAIN membership')
        for suffix,first,key in [('image','images','a_sha256'),('label','labels','label_sha256')]:
            rel=Path(r['native_'+suffix+'_relative'])
            require(rel.parts[:2]==(first,'base') and len(rel.parts)==3,'TRAIN file scope')
            verify(root/rel,r[key])
    require(len(checked)==1336 and len(idx.by_polygon)==521 and
            len({r['source_id'] for r in idx.records})==345,'TRAIN coverage')
    for r in idx.records:
        require(r['source_id'] in idx.train and r['split']=='train' and int(r['class_id'])!=5,'repair scope')
        for k,field in [('n','n_sha256'),('source_valid','source_valid_mask_sha256'),('n_valid','n_valid_mask_sha256')]:
            verify(idx.asset_path(r,k),r[field])
    val,_=approved_val(profile(42))
    require(val['val_metadata']['val_files_sha256']==VAL_FILES_SHA,'VAL binding')
    labels=frozen_val_labels(val)
    require(len(labels)==154 and sum(len(v['classes']) for v in labels.values())==296,'VAL support')
    return dict(train=len(idx.train),bound_files=len(checked),pairs=len(idx.by_polygon),sources=345,
                identity=data.NATIVE_IDENTITY_SHA256,manifest=data.MANIFEST_SHA256,metadata=VAL_FILES_SHA,
                val_images=len(labels),val_instances=296,content=digest(sorted(checked.values())))


def cpu():
    from tools.pcss_phase4.replay_packets import verify_replay
    from tools.pcss_phase4.initialize import verify_preseal
    from tools.pcss_phase2.packets import reference,pilot_packets
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized(),'CPU preflight')
    from .supervise import validate_sources
    validate_sources()
    live=snapshot()
    admit(live,forecast(),gpu=True)
    assets=dataset()
    require(check()==read(OUT/'PROTOCOL.json'),'recipe replay')
    require(sha256(pilot_packets.FROZEN_ROOT/'summary.json')==pilot_packets.FROZEN_SUMMARY_SHA256,'seed42')
    s=manifest(42)
    for epoch in range(200):
        rows=reference(epoch)
        require(len(rows)==21 and all(r['native']['augmented_tensors_sha256']==s['inputs'][21*epoch+i][4]
                for i,r in enumerate(rows)),'seed42 epoch')
    manifest(142)
    c=profile(142)
    replay=verify_replay(Path(c['replay_root']),REPLAY)
    init=Path('/root/p4init_seed142_20261208/INITIALIZATION_RECEIPT.json')
    require(sha256(init)==INIT and replay['active_steps']==3930 and replay['matched_polygons']==495,'seed142')
    verify_preseal(read(init),c)
    identities={}
    for seed in (42,142):
        for arm in MATRIX['arms']:
            a=build(arm,seed,device='cpu')
            identities[f'{arm}_{seed}']=a.identity
            del a
        ids=[identities[f'{arm}_{seed}'] for arm in MATRIX['arms']]
        require(len(set(a['rng'] for a in ids))==1 and
                all(len({x['hashes'][i] for x in ids if x['hashes'][i]})==1 for i in range(3)),'head parity')
        require(build('J0',seed,legacy=True,device='cpu').identity['hashes']==ids[0]['hashes'],'legacy parity')
    require(not torch.cuda.is_initialized(),'unexpected CUDA')
    bind(snapshot(),live)
    return dict(protocol=PIN,operations=OPS_PIN,start=server_policy(),host=live,assets=assets,identities=identities,
                pass_cpu=True,epochs=400,updates=0,val=0)


if __name__=='__main__':
    start=time.time()
    out=Path(sys.argv[1])
    require(out.parent==ROOT/'admission' and out.resolve(strict=True)==out,'admission scope')
    result=cpu()
    result.update(seconds=time.time()-start,source=read(SOURCE.parent/'DEPLOYED.json')['commit'])
    print(seal(out/'PASS.json',result))
