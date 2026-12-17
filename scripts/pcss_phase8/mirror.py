"""Mirror immutable claim/close pairs; reserve the full amount of every unclosed job."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import re
from scripts.pcss_phase6b.remote import remote
from .policy import ROOT,PIN,check
from tools.exp18.common import require,sha256,digest,write_json_exclusive


def collect():
    blob=remote("CUDA_VISIBLE_DEVICES='' /root/p5env_y26_seed42_20261210/.venv/bin/python -B -",b"""
from pathlib import Path
import json
root=Path('/root/p8_20261218/jobs')
assert root.resolve(strict=True)==root
data={}
for d in sorted(root.iterdir()):
    assert d.resolve(strict=True)==d
    rec={}
    for name in ['CLAIM','CLOSE','RESULT','PAIR','HEARTBEAT']:
        f=d/(name+'.json')
        if f.is_file():
            assert f.resolve()==f and f.stat().st_size<2**20
            rec[name]=f.read_text()
    data[d.name]=rec
print(json.dumps(data))
""")
    return json.loads(blob)


def mirror():
    base=Path(os.environ['P8_ARCH'])/'ledger'
    base.mkdir(exist_ok=True)
    current=collect()
    require({p.name for p in base.iterdir() if p.is_dir()}<=current.keys(),'missing remote job')
    charged,reserved=Counter(),Counter()
    rows=[]
    for name,files in current.items():
        require(re.fullmatch(r'(HISTORY|[ABC]0[1-4])_[a-z0-9_]+_[0-9]{2}',name),'unsafe ledger key')
        d=base/name
        d.mkdir(exist_ok=True)
        for k,v in files.items():
            if k=='HEARTBEAT':
                continue
            p=d/(k+'.json')
            if not p.exists():
                with p.open('xb') as f:
                    f.write(v.encode())
                    f.flush()
                    os.fsync(f.fileno())
            require(p.read_bytes()==v.encode(),'changed receipt '+name)
        claim=json.loads(files['CLAIM'])
        pin=sha256(d/'CLAIM.json')
        require(claim['plan']==PIN and claim['id']==name,'identity')
        row=dict(job=name,source=claim['code'],claim=pin)
        if 'CLOSE' in files:
            end=json.loads(files['CLOSE'])
            require(end['claim']==pin and end['status'] in ('PASS','FAILED') and
                    end['charge'].keys()==claim['reserve'].keys() and
                    all(0<=v<=claim['reserve'][k] for k,v in end['charge'].items()),'unreconciled close')
            if end['status']=='PASS':
                require(sha256(d/'RESULT.json')==end['receipt'] and json.loads(files['RESULT'])['claim']==pin,
                        'job result')
            row.update(status=end['status'],spent=end['charge'],receipt=end['receipt'])
            charged.update(end['charge'])
        else:
            row.update(status='RESERVED',held=claim['reserve'])
            reserved.update(claim['reserve'])
        rows.append(row)
    remain=check([charged],reserved)
    doc=dict(rows=rows,charged=dict(charged),reserved=dict(reserved),job_limits_remaining=remain)
    path=base/(digest(doc)+'.json')
    if not path.exists():
        write_json_exclusive(path,doc)
    require(json.loads(path.read_bytes())==doc,'local ledger')
    print('MIRRORED',len(rows),dict(charged),dict(reserved),sha256(path))
    return doc


if __name__=='__main__':
    mirror()
