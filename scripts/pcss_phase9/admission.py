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


def cpu():
    from tools.pcss_phase4.replay_packets import verify_replay
    from tools.pcss_phase4.initialize import verify_preseal
    from tools.pcss_phase2.packets import reference,pilot_packets
    import torch
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized(),'CPU preflight')
    live=snapshot()
    admit(live,forecast(),gpu=True)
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
    return dict(protocol=PIN,host=live,identities=identities,pass_cpu=True,epochs=400,updates=0,val=0)


if __name__=='__main__':
    start=time.time()
    out=Path(sys.argv[1])
    require(out.parent==ROOT/'admission' and out.resolve(strict=True)==out,'admission scope')
    result=cpu()
    result.update(seconds=time.time()-start,source=read(SOURCE.parent/'DEPLOYED.json')['commit'])
    print(seal(out/'PASS.json',result))
