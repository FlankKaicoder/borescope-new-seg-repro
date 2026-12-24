"""Replay the interrupted prefix in a private Windows sandbox, byte-copy under an exact roster only."""
from .recovery import schedule,lines,prefix,publish_prefix
from .policy import OUT,private,read,sha256,seal,require,PIN
from .archive import read_index
from .coordinator import closed
from .qualification import qualified
from .release_n2 import NODE
from .rotation import failed_cache_pin
from .gradient_hold import active_holds
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory


def run(key):
    from . import recovery
    root=private()
    bad=root/'segments'/key
    failure=read(bad/'FAILURE.json')
    c=read(bad/'restored/CLAIM.json')
    s=read(bad/'CLOSE.json')
    log=(bad/'restored/worker.log').read_text(encoding='utf8',errors='replace')
    require(not s['ok'] and not s['charges'] and failure['node']==NODE and 'suffix=prefix(c,out,log)' in log
            and log.rstrip().endswith('ValueError: TRAIN-only engineering rejects a VAL path') and
            failure['content']==read_index(bad/'restored',read(bad/'MANIFEST.json')),'unexpected failure')
    src=root/'segments'/c['repair']
    old=src/'restored'
    require(read(src/'FAILURE.json')['content']==read_index(old,read(src/'MANIFEST.json')) and
            c['history_close']==sha256(src/'CLOSE.json') and c['observer']==qualified(),'ancestry')
    headers={k:failed_cache_pin(v['id'])['failure'] for k,v in
             [(p.stem,read(p)) for p in (root/'ledger/holds').glob('*.json')]
             if k.split('_')[1] in ('A0','P0','SP')}
    require(not active_holds() and len(headers)==6 and NODE not in closed(),'retry eligibility')
    with TemporaryDirectory(dir=root/'logs') as tmp:
        import shutil
        base=Path(tmp).resolve()
        initial=base/'jobs'/c['repair']
        initial.mkdir(parents=True)
        new=base/'jobs'/key/'run'
        new.mkdir(parents=True)
        for home,rel in [(src,'CLOSE.json'),(src,'MANIFEST.json'),(old,'run/steps.jsonl')]:
            (initial/rel).parent.mkdir(exist_ok=True)
            shutil.copyfile(home/rel,initial/rel)
        with patch.object(recovery,'ROOT',base):
            with (new/'steps.jsonl').open('x',encoding='ascii') as w:
                tail=prefix(c,new,w)
            rows=lines(new/'steps.jsonl')
            original=lines(old/'run/steps.jsonl')
            require(rows==original[:420] and list(tail)==list(range(946,1040))
                    and list(tail.values())==original[420:] and not (new/'val').exists(),'prefix replay')
            for name in c['reuse']:
                (initial/'run'/name).parent.mkdir(exist_ok=True)
                shutil.copyfile(old/'run'/name,initial/'run'/name)
            try:
                publish_prefix(dict(c,reuse={**c['reuse'],'val/other.json':'0'*64}),new)
            except ValueError as e:
                require('allowlist' in str(e),'unexpected failure')
            else:
                raise AssertionError('accepted extraneous path')
            publish_prefix(c,new)
            require(len(c['reuse'])==76 and all(sha256(new/k)==v for k,v in c['reuse'].items()),'published prefix')
    return dict(protocol=PIN,observer=qualified(),failure=sha256(bad/'FAILURE.json'),charged=s['charges'],
                manifest=failure['manifest'],preserved=76,val_assets=48,prefix=420,tail=len(tail),
                headers=headers,extra_path_rejected=True)
