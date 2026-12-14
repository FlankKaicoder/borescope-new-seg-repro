"""Metadata only for historical checkpoint paths. No directory discovery, no data trees."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from governance import check, save, load

REMOTE=r"""
import json,os,stat,re,collections
from pathlib import Path
import subprocess
result={}
for p in names:
    assert p.startswith(('/root/autodl-tmp/','/tmp/','/root/p')) and p.endswith('.pt')
    assert not re.search('test|dataset|images|labels|original|raw|损伤训练数据集',p,re.I)
    path=Path(p)
    assert '..' not in path.parts
    if not all(not d.is_symlink() for d in reversed(path.parents)):
        result[p]=dict(state='linked parent held')
        continue
    try:
        s=path.lstat()
    except FileNotFoundError:
        result[p]=dict(state='absent')
        continue
    if not stat.S_ISREG(s.st_mode):
        result[p]=dict(state='nonregular held')
        continue
    result[p]=dict(state='present',device=s.st_dev,inode=s.st_ino,nlink=s.st_nlink,
        bytes=s.st_size,allocated=s.st_blocks*512,mount='data' if s.st_dev==os.stat('/root/autodl-tmp').st_dev else 'system')
print(json.dumps(result))
"""

def main(r):
    prev=r.parent/'pcss-phase4-storage-governance-20261210/historical/historical_live_inventory.json'
    names=set(p for p,z in load(prev)['by_path'].items() if p.endswith('.pt') and z['live']['status']=='REGULAR'
              and not re.search('test|dataset|images|labels|original|raw|损伤训练数据集',p,re.I))
    names.update(p for p in load(r/'protection/PROTECTED_BEFORE.json')['files'] if p.endswith('.pt'))
    src='names='+repr(sorted(names))+'\n'+REMOTE
    proc=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
           '-o','HostKeyAlias='+os.environ['R3_KEY'],'borescope7','/root/miniconda3/bin/python -B -'],input=src.encode(),
           capture_output=True,check=True,timeout=120)
    observed=json.loads(proc.stdout)
    check(set(observed)==names,'Historical paths differ')
    inventory={}
    for mount in ('data','system'):
        records=[x for x in observed.values() if x.get('mount')==mount]
        seen={(x['device'],x['inode']):x for x in records}
        inventory[mount]=dict(paths=len(records),unique=len(seen),allocation=sum(x['allocated'] for x in seen.values()))
    inventory['excluded'] = len(names)-inventory['data']['paths']-inventory['system']['paths']
    save(r/'HISTORIC_HOLDS.json',dict(summary=inventory,observed=observed))
    print(inventory)
if __name__=='__main__':
    main(Path(sys.argv[1]))
