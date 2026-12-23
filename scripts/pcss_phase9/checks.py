"""Audit legacy numerical states and serialize allocation receipts without training."""
from .policy import private, OUT, PIN, require, seal, digest, read, point, sha256, TRACK, PLAN
from .state import NATIVE, numeric


def check_history():
    import torch
    from tools.exp18.checkpoint import state_hash
    torch.set_num_threads(2)
    out={}
    for row in read(OUT/'HISTORY.json')['archives']:
        seed=row['seed']
        base=private()/f'history/{seed}'
        require(sha256(base/'reference.json')==row['reference_sha'],'reference')
        ref=read(base/'reference.json')
        require(len(ref['inputs'])==4200 and len(ref['numerical'])==105 and
                digest(ref['inputs'])==row['input_digest'],'inputs')
        table={}
        for filename,pin in ref['states'].items():
            p=base/filename
            require(sha256(p)==pin,'restored state bytes')
            x=torch.load(p,map_location='cpu',weights_only=True)
            e=x['epoch']
            require(filename==f'E{e:03}.pt' and x['step']==x['ema']['updates']==21*e
                    and x['ema']['head_active_updates']==0 and len(x['state'])==561
                    and x['role_state_sha256']=={'MASTER':state_hash(x['state']),'EMA':state_hash(x['ema']['state'])}
                    and len(x['optimizer']['state'])==(290 if e else 0)
                    and [len(g['params']) for g in x['optimizer']['param_groups']]==[101,90,100]
                    and all(g['betas']==(.937,.999) for g in x['optimizer']['param_groups'])
                    and x['scheduler']['last_epoch']==e-1,'legacy state')
            if not e:
                require(x['role_state_sha256']['MASTER']==x['role_state_sha256']['EMA']==NATIVE[seed],'E000')
            else:
                require(all(int(z['step'])==x['step'] for z in x['optimizer']['state'].values()),'legacy slots')
            table[str(e)]=numeric(x,old=True)
        out[str(seed)]=table
    cols=('step','lr','betas','weight_decay','accumulate')
    sched=digest([[p[k] for k in cols] for p in map(point,range(1,4201))])
    require(sched=='568e8d1f9e3a8eed2595ce32d638173f5ce0f6c86243db54fc6a0c7cb49b94dc','approved grid')
    print(seal(OUT/'NUMERIC.json',dict(protocol=PIN,history=out,fields=list(cols),schedule=sched)))


if __name__=='__main__':
    check_history()
