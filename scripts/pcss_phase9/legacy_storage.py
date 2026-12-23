"""Phase 9 exact B2 and B3 recovery evidence. This module has no deletion operation."""
from pathlib import Path, PurePosixPath
import gzip
import hashlib
import json
import tarfile
import time
from .policy import SOURCE,OUT,PIN,STO,read,private,require,seal,digest,sha256


def allowlist():
    paths={}
    for kind,e in [('formal',200),('smoke',5)]:
        root=f'/root/p8_20261218/jobs/C02_{kind}_01/j1'
        for t in range(0,e+1,5):
            paths[f'{root}/checkpoints/E{t:03}.pt']='B2'
            if t:
                for r in ('MASTER','EMA'):
                    paths[f'{root}/predictions/{t:03}_{r}.npz']='B2'
    for k in ('R04','B01','B02'):
        for e in (0,5):
            if k=='R04' and e==0:
                continue
            paths[f'/root/p7_20261215/{k}/smoke01/j0/checkpoints/E{e:03}.pt']='B3'
    return paths


def validate(table):
    allow=allowlist()
    require(set(table)==set(allow) and len(table)==STO['historic_count'],'exact path set')
    compact=''.join(f'{p} {r[0]} {r[1]}\n' for p,r in sorted(table.items()))
    ids={p:[r[3],r[1],*r[4:7]] for p,r in table.items()}
    require(sum(r[1] for r in table.values())==STO['historic_bytes'] and
            hashlib.sha256(compact.encode()).hexdigest()==STO['historic_hash'] and
            hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()==STO['legacy_stat_without_dev']
            and all(len(r)==7 and r[2]==74 for r in table.values()),'historical identity')
    return allow


def recovered(file):
    import io
    import torch
    x=torch.load(io.BytesIO(file),weights_only=True,map_location='cpu')
    require(isinstance(x,dict) and all(k in x for k in ('state','ema','optimizer','scheduler')),'training state')
    return len(x['state'])


def windows_verify():
    import torch
    torch.set_num_threads(2)
    from .archive import read_index,clean_name
    base=private().parent/'pcss-phase8-20261218'
    paths=allowlist()
    data={}
    docs={}
    for kind,count in (('formal',626),('smoke',31)):
        name=f'C02_{kind}_01'
        d=base/'packages'/name
        f=d/'ARM01.tar.gz'
        doc=read(d/'VERIFIED.json')
        index=read(d/'MANIFEST.json')
        require(doc==read(SOURCE/f'results/pcss_phase8/C02/{kind}/ARCHIVE.json') and
                doc['status']=='VERIFIED' and doc['closed']==doc['job']==name and
                doc['members']==len(index)==count and sha256(d/'MANIFEST.json')==doc['inventory'] and
                f.stat().st_size==doc['bytes'] and sha256(f)==doc['sha256'] and
                read(d/'TRANSFER.json')==dict(bytes=doc['bytes'],sha256=doc['sha256'],file=f.name),'archive binding')
        independent=read_index(d/'restored',index)
        seen=set()
        pts=0
        with tarfile.open(f,'r|gz',bufsize=1048576) as tar:
            for ent in tar:
                n=clean_name(ent.name).as_posix()
                require(ent.isfile() and n in index and n not in seen and ent.size==index[n][1],'member set')
                body=tar.extractfile(ent).read()
                require(hashlib.sha256(body).hexdigest()==index[n][0],'member recovery')
                dest=f'/root/p8_20261218/jobs/{name}/'+n
                if dest in paths:
                    if n.endswith('.pt'):
                        require(recovered(body)>0,'restore')
                        pts+=1
                    data[dest]=index[n]
                seen.add(n)
                del body
        require(seen==index.keys() and pts==doc['states'],'all members and states')
        docs[name]=dict(sha=doc['sha256'],index=doc['inventory'],members=count,reopened=independent,
                        states=pts,close=index['CLOSE.json'][0])
    d=base/'legacy_smoke'
    index=read(d/'INDEX.json')
    for x in index:
        source=x['source']
        dest=source['path']
        if paths.get(dest)!='B3':
            continue
        f=d/x['archive']
        p=PurePosixPath(dest)
        require(f.name==p.parts[3]+'_'+p.name+'.gz' and f.resolve(strict=True)==f and f.parent==d and
                f.stat().st_size==x['bytes'] and sha256(f)==x['archive_sha'],'P7 package')
        with gzip.open(f,'rb') as member:
            body=member.read()
        a=source['stat']
        require(len(body)==a[2] and hashlib.sha256(body).hexdigest()==source['sha256'] and
                recovered(body)>0 and dest not in data,'P7 recovery')
        data[dest]=[source['sha256'],a[2],a[0],a[1],*a[3:6]]
        docs[f.name]=dict(sha=x['archive_sha'],index=sha256(d/'INDEX.json'),meta=source['meta'])
    validate(data)
    evidence=dict(protocol=PIN,documents=docs,table=data)
    p=private()/'ledger/legacy'/f'{digest(evidence)}.json'
    pin=seal(p,evidence)
    require(read(p)==evidence,'independent recovery readback')
    return dict(pin=pin,**evidence)


if __name__=='__main__':
    proof=windows_verify()
    result=dict(protocol=PIN,count=len(proof['table']),bytes=STO['historic_bytes'],members=657+5,
                training_states=48,windows_receipt=proof['pin'],files_removed=0,scope='windows_offline')
    print(seal(OUT/'RECOVERY_01.json',result))
