"""Copy the exact TRAIN input at a closed L2 failure. No evaluation or packet deserialization."""
import json
import re
import shlex
from .archive import read_index,restore_package
from .coordinator import env,root_for
from .gradient_hold import measure
from .link import remote
from .policy import TMP,OUT,PIN,PY,private,safe_id,require,read,sha256,seal,digest
from .resources import windows_space
from .recovery import lines

INSPECT=r"""
from scripts.pcss_phase9.policy import *
job=ROOT/'jobs'/safe_id(key)
c=read(job/'CLAIM.json')
require(c['protocol']==PIN and c['id']==key and not read(job/'CLOSE.json')['ok']
        and sha256(job/'CLOSE.json')==closed and not (job/'run/DONE.json').exists(),'owner')
parent=TMP/key/role/'epoch_cache'
epoch,b=divmod(u-1,21)
prefix=f'{epoch-c["start"]:06}_'
f,=parent.glob(prefix+'*')
require(TMP.parent.is_mount() and f.resolve(strict=True)==f and re.fullmatch(prefix+r'[a-f0-9]{32}',f.name),
        'unexpected TRAIN packet directory')
s=read(f/'spec.json')
m=read(f/'manifest.json')
p=s['bindings']['pilot']
require(s['epoch']==m['epoch']==epoch and p['arm_id']==role and p['seed']==c['seed']
        and p['lease']==key and p['protocol']==PIN and p['method']==c['arm']
        and digest(s['bindings'])==m['bindings'] and len(m['packets'])==21,'TRAIN provenance')
token=parent/'_commits'/(f.name+'.json')
require(read(token)==dict(manifest_sha256=digest(m)),'uncommitted packet')
name=f'batch_{b:03}.packet'
row=m['packets'][b]
idx={}
for file in [f/name,f/'manifest.json',f/'spec.json',token]:
    st=file.lstat()
    require(file.resolve(strict=True)==file and file.is_file() and st.st_nlink==1 and
            st.st_dev==TMP.parent.stat().st_dev,'packet file')
    idx[file.relative_to(parent).as_posix()]=[sha256(file),st.st_size]
require(row['file']==name and idx[f.name+'/'+name]==[row['sha256'],row['bytes']],'input bytes')
print(json.dumps(dict(directory=f.name,index=idx)))
"""


def preserve(key):
    d=private()/'segments'/safe_id(key)
    base=d/'restored'
    proof=read(d/'FAILURE.json')
    c=read(base/'CLAIM.json')
    require(c['protocol']==proof['protocol']==PIN and c['id']==proof['id']==key and
            proof['status']=='HOLD_EVIDENCE' and proof['close']==sha256(d/'CLOSE.json') and
            proof['manifest']==sha256(d/'MANIFEST.json') and
            proof['content']==read_index(base,read(d/'MANIFEST.json')),'failure provenance')
    measure((base/'worker.log').read_text(encoding='utf8',errors='replace'))
    require(c['stage'] in ('smoke','formal') and c['arm'] in ('S0','S1','P0','A0','SP'),'scope')
    role='c2' if c['arm'] in ('P0','A0','SP') else ('c0' if c['seed']==142 else 'j0')
    u=c['start']*21+len(lines(base/'run/steps.jsonl'))+1
    epoch,b=divmod(u-1,21)
    dest=private()/'fault_inputs'/key
    if not (dest/'INDEX.json').exists():
        header=f"key={key!r}\nrole={role!r}\nclosed={proof['close']!r}\nu={u!r}\n"
        cmd=env(root_for(c['commit']))+f'{PY} -B -'
        idx=json.loads(remote(cmd,(header+INSPECT).encode()))
        seal(dest/'INDEX.json',idx)
    data=read(dest/'INDEX.json')
    folder=data['directory']
    index=data['index']
    name=f'batch_{b:03}.packet'
    require(re.fullmatch(f'{epoch-c["start"]:06}_'+r'[a-f0-9]{32}',folder) and
            set(index)=={folder+'/'+n for n in (name,'spec.json','manifest.json')}|{'_commits/'+folder+'.json'},
            'exact evidence list')
    size=sum(v[1] for v in index.values())
    require(0<size<128*2**20,'bounded TRAIN input')
    root=dest/'restored'
    if not all((root/r).is_file() for r in index):
        windows_space(private(),size)
        src=TMP/key/role/'epoch_cache'
        blob=remote(f'cd {src}; tar -cf - -- '+shlex.join(sorted(index)),timeout=350)
        restore_package(blob,root,index)
    val=read_index(root,index)
    m=read(root/folder/'manifest.json')
    spec=read(root/folder/'spec.json')
    packet=m['packets'][b]
    require(m['epoch']==spec['epoch']==epoch and spec['bindings']['pilot']['lease']==key
            and digest(spec['bindings'])==m['bindings'] and digest(m)==read(root/'_commits'/(folder+'.json'))['manifest_sha256']
            and packet['file']==name and packet['sha256']==sha256(root/folder/name),'independent recovery')
    doc=dict(node=c['node'],u=u,failure=sha256(d/'FAILURE.json'),members=len(index),bytes=size,
             packet_size=packet['bytes'],content=val,index=sha256(dest/'INDEX.json'))
    pin=seal(dest/'VERIFIED.json',doc)
    return dict(**doc,receipt=pin)


def run():
    keys=[f.parent.name for f in (private()/'segments').glob('*/FAILURE.json')
          if 'ValueError: domain joint L2 ' in (f.parent/'restored/worker.log').read_text(errors='replace')]
    rows=[preserve(k) for k in sorted(keys)]
    require(len(set(r['node'] for r in rows))==len(rows)==10 and
            sum(r['node'].startswith('smoke_') for r in rows)==9,'L2 incidents')
    return seal(OUT/'engineering/FAULT_INPUTS.json',dict(protocol=PIN,rows=rows,bytes=sum(r['bytes'] for r in rows),
                members=sum(r['members'] for r in rows),status='VERIFIED_PRIVATE_TRAIN_INPUTS'))


if __name__=='__main__':
    print(run())
