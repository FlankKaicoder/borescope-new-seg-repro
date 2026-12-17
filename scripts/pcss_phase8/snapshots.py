"""Derive comparison hashes from immutable CPU readbacks without rewriting checkpoints."""
import json
import os
from pathlib import Path
from tools.exp18.common import sha256,require,write_json_exclusive


def hashes(data):
    from tools.exp18.checkpoint import state_hash
    return {k:state_hash(v) for k,v in data.items() if k not in ('owner','bindings')}


def main():
    import torch
    from tools.exp18.checkpoint import state_hash
    torch.set_num_threads(1)
    source=Path(os.environ['P7_ARCH'])
    dest=Path(os.environ['P8_ARCH'])/'restore'
    pins=json.loads(Path('configs/pcss_phase8/history.json').read_bytes())
    results={}
    for t in ('B02','R01','F01','F03'):
        results[t]={}
        for e in ((0,5) if t.startswith('F') else (0,5,185,190,200)):
            key=f'checkpoints/E{e:03}.receipt.json'
            side=source/t/'input01'/key
            require(sha256(side)==pins[t][key],'receipt')
            receipt=json.loads(side.read_bytes())
            p=dest/t/f'E{e:03}.pt'
            require(sha256(p)==receipt['sha256'],'recovered state')
            data=torch.load(p,map_location='cpu',weights_only=True)
            require(state_hash(data)==receipt['payload_state_sha256'],'CPU hash')
            results[t][str(e)]=hashes(data)
    for name,keys in (('snapshots',('B02','R01')),('fine_snapshots',('F01','F03'))):
        dest_path=Path('configs/pcss_phase8')/(name+'.json')
        proof={k:results[k] for k in keys}
        if dest_path.exists():
            require(json.loads(dest_path.read_bytes())==proof,'changed CPU receipt')
        else:
            write_json_exclusive(dest_path,proof)


if __name__=='__main__':
    main()
