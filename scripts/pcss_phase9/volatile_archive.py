"""Read-only capture of this study's volatile TRAIN batch evidence. Verify the compressed members offline."""
from pathlib import Path
import hashlib
import json
import tarfile
import os
from .archive import clean_name
from .policy import CAL,private,OUT,TMP,read,sha256,digest,require,seal,PIN
from .study_index import CompletedStudy
from .link import remote
from .resources import windows_space
from .coordinator import retry

SCAN=r"""
from pathlib import Path
import json,hashlib,stat,os
root=Path.cwd()
if str(root)+'/' in Path('/proc/net/unix').read_text():
    raise ValueError('active TRAIN socket')
out={}
for p in sorted(root.rglob('*')):
    if p.is_symlink() or p.resolve(strict=True)!=p:
        raise ValueError('link')
    if p.is_dir():
        continue
    stat1=p.lstat()
    if stat.S_ISSOCK(stat1.st_mode) and p.name.startswith('listener-') and stat1.st_size==0:
        continue
    rel=p.relative_to(root)
    if not stat.S_ISREG(stat1.st_mode) or stat1.st_nlink!=1 or stat1.st_dev!=root.stat().st_dev or \
       p.suffix not in ('.json','.packet','.cache') or 'test' in [x.lower() for x in rel.parts]:
        raise ValueError('unknown volatile item')
    with p.open('rb') as f:
        pin=hashlib.file_digest(f,'sha256').hexdigest()
    out[rel.as_posix()]=[pin,stat1.st_size]
print(json.dumps(out))
"""


def verify(folder,idx,marks):
    all_items={}
    for name,r in marks.items():
        file=folder/clean_name(name)
        require(sha256(file)==r['sha256'] and file.stat().st_size==r['bytes'],'compressed file integrity')
        items={}
        with tarfile.open(file,mode='r|gz',bufsize=1024*1024) as archive:
            for item in archive:
                key=clean_name(item.name).as_posix()
                require(item.isfile() and key not in all_items and key in idx and
                        idx[key][1]==item.size,'unexpected member')
                member=archive.extractfile(item)
                h=hashlib.sha256()
                n=0
                while b:=member.read(1048576):
                    h.update(b)
                    n+=len(b)
                require([h.hexdigest(),n]==idx[key],'TRAIN member content')
                items[key]=all_items[key]=idx[key]
        require(digest(items)==r['inventory'],'chunk membership')
    require(all_items==idx,'preserved volatile inventory')
    return digest(all_items)


def capture():
    study=CompletedStudy()
    home=private()
    target=home/'volatile'
    target.mkdir(exist_ok=True)
    if (target/'VERIFIED.json').exists():
        doc=read(target/'VERIFIED.json')
        require(sha256(target/'INDEX.json')==doc['index'] and doc['study']==study.pin,'volatile sources')
        idx=read(target/'INDEX.json')
        inventory=doc['files']
    else:
        def scan():
            return json.loads(remote(f'cd {TMP}; /root/miniconda3/bin/python3 -I -S -B -',SCAN.encode(),timeout=330))
        idx=retry(scan)
        jobs={p.name for p in (home/'segments').iterdir()}
        cal=study.receipts['calibrate']['id']
        jobs.update(f'{cal}_{t}{s}_{e}' for t in ('m','q') for s in CAL['seeds'] for e in CAL['states'])
        require(all(clean_name(k).parts[0] in jobs for k in idx),
                'unknown volatile owner')
        owners={k.split('/',1)[0] for k in idx if k.endswith('.packet')}
        require(owners=={p.name for p in (home/'fault_inputs').iterdir()},'fault roster')
        for key in owners:
            data=read(home/'fault_inputs'/key/'INDEX.json')['index']
            for suffix,v in data.items():
                candidates=[val for p,val in idx.items() if p.startswith(key+'/') and p.endswith('/'+suffix)]
                require(candidates==[v[:2]],'corresponding fault input')
        seal(target/'INDEX.json',idx)
        groups=[]
        for suffix in ('.packet','.json','.cache'):
            group={}
            total=0
            for name,info in sorted(idx.items()):
                if not name.endswith(suffix):
                    continue
                require(0<=info[1]<128*2**20,'size bound')
                if group and (total+info[1]>240*2**20 or len(group)>=7000):
                    groups.append(group)
                    group={}
                    total=0
                group[name]=info
                total+=info[1]
            if group:
                groups.append(group)
        windows_space(home,sum(v[1] for i,g in enumerate(groups) if not (target/f'train_{i:03}.tar.gz').exists()
                               for v in g.values())+128*2**20)
        inventory={}
        for i,group in enumerate(groups):
            name=f'train_{i:03}.tar.gz'
            p=target/name
            if not p.exists():
                names=b''.join(k.encode()+b'\0' for k in group)
                def collect():
                    return remote(f'cd {TMP}; set -o pipefail; tar --format=gnu --no-recursion -cf - --null -T - | gzip -n -1',
                                  names,timeout=620)
                block=retry(collect)
                tmp=p.with_suffix('.writing')
                with tmp.open('xb') as f:
                    f.write(block)
                    f.flush()
                    os.fsync(f.fileno())
                require(sha256(tmp)==hashlib.sha256(block).hexdigest(),'transmission')
                tmp.rename(p)
                del block
            inventory[name]=dict(sha256=sha256(p),bytes=p.stat().st_size,inventory=digest(group))
            if (i+1)%5==0:
                print('Captured',i+1,len(groups),flush=True)
        require(retry(scan)==idx,'volatile source drift')
    pin=verify(target,idx,inventory)
    doc=seal(target/'VERIFIED.json',dict(study=study.pin,index=sha256(target/'INDEX.json'),files=inventory))
    return seal(OUT/'engineering/VOLATILE.json',dict(study=study.pin,protocol=PIN,proof=doc,content=pin,
                  total_bytes=sum(r[1] for r in idx.values()),compressed_bytes=sum(r['bytes'] for r in inventory.values()),
                  counts={suffix:sum(k.endswith(suffix) for k in idx) for suffix in ('.json','.packet','.cache')},
                  archives=len(inventory)))


if __name__=='__main__':
    print(capture())
