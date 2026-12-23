"""Synchronous one-chunk escrow. Windows holds the full FP32 cache, never the GPU host."""
import time
from pathlib import Path
import os
import re
from .policy import ROOT,TMP,PIN,private,seal,safe_id,read,sha256,digest,require,GIB,sync
from .resources import windows_space


def safe_cache(name):
    require(re.fullmatch(r'(g|j)_(42|142)_\d{3}_\d{4}',name),'cache name')
    return name


class Exchange:
    def __init__(self,folder,c):
        self.requests=folder/'exchange'
        self.requests.mkdir()
        self.stage=TMP/c['id']/'vectors'
        self.stage.mkdir()
        require(self.stage.resolve(strict=True)==self.stage and self.stage.stat().st_dev==TMP.parent.stat().st_dev,'stage scope')
        self.mail=ROOT/'mail'/c['id']
        self.end=c['deadline']
        self.n=0
        self.size=0

    def transfer(self,direction,items):
        require(direction in ('put','get') and 0<len(items)<=4,'chunk')
        self.n+=1
        tag=f'{self.n:04}'
        for name in items:
            safe_cache(name)
        size=sum(x['bytes'] for x in items.values())
        require(size<=300*1024**2,'chunk ceiling')
        if direction=='put':
            self.size+=size
            require(self.size<=12*GIB,'gradient cap')
            for k,v in items.items():
                p=self.stage/(k+'.pt')
                require(p.stat().st_size==v['bytes'] and sha256(p)==v['sha'],'cache creation')
        req=dict(request=tag,kind=direction,protocol=PIN,items=items,bytes=size)
        path=self.requests/(tag+'.json')
        seal(path,req)
        ack=self.mail/(tag+'.ack')
        due=min(self.end-600,time.time()+600)
        while not ack.exists() or ack.stat().st_size==0:
            require(time.time()<due,'gradient exchange timeout')
            time.sleep(1)
        for _ in range(10):
            try:
                data=read(ack)
                break
            except ValueError:
                time.sleep(.5)
        require(data['request_sha']==sha256(path) and data['verified']==digest(items),'cache ACK')
        for name,meta in items.items():
            p=self.stage/(name+'.pt')
            require(p.resolve(strict=True)==p and p.stat().st_nlink==1 and p.stat().st_size==meta['bytes']
                    and sha256(p)==meta['sha'],'channel content')
        seal(self.requests/(tag+'.ack'),data)

    def retire(self,items):
        tag=f'{self.n:04}'
        proof=self.requests/(tag+'.ack')
        require(read(proof)['verified']==digest(items),'chunk has no receipt')
        seal(self.requests/(tag+'.intent'),dict(ack=sha256(proof),names=list(items)))
        for name,meta in items.items():
            f=self.stage/(safe_cache(name)+'.pt')
            require(f.resolve(strict=True)==f and f.stat().st_nlink==1 and f.stat().st_dev==TMP.parent.stat().st_dev
                    and sha256(f)==meta['sha'],'scoped cache retirement')
            f.unlink()
        sync(self.stage)
        seal(self.requests/(tag+'.closed'),dict(ack=sha256(proof),at=time.time()))


def service(key):
    from .link import remote,readback,upload
    from .measurement import fetch_cache
    from .archive import restore_package,read_index
    from io import BytesIO
    import tarfile
    key=safe_id(key)
    require(key.startswith('calibrate_'),'job class')
    root=private()/'gradients'/key
    stage=TMP/key/'vectors'
    mailbox=ROOT/'mail'/key
    remote_dir=ROOT/'jobs'/key/'run/exchange'
    tag=f"{len(list(root.glob('*.ack')))+1:04}"
    req=remote_dir/(tag+'.json')
    sent=root/(tag+'.prepared')
    dest=mailbox/(tag+'.ack')
    if sent.exists():
        ack=read(sent)
        import json
        upload(dest,json.dumps(ack,sort_keys=True).encode())
        require(readback(dest)==ack,'recovered cache ACK')
        seal(root/(tag+'.ack'),ack)
        return True
    head=remote(f'if test -s {req}; then cat {req};fi')
    if not head:
        return False
    import json,hashlib
    doc=json.loads(head)
    items=doc['items']
    require(doc['protocol']==PIN and doc['request']==tag and len(items)<=4 and
            sum(v['bytes'] for v in items.values())==doc['bytes']<=300*1024**2,'chunk envelope')
    index={safe_cache(n)+'.pt':[v['sha'],v['bytes']] for n,v in items.items()}
    windows_space(private(),(doc['bytes'] if doc['kind']=='put' else 0)+4096,gradient=True)
    start=time.time()
    target=root/'restored'
    if doc['kind']=='put':
        files=' '.join(index)
        blob=remote(f'cd {stage}; tar -cf - -- {files}',timeout=550)
        stream=restore_package(blob,target,index)
        del blob
        for k,v in items.items():
            obj=fetch_cache(target/(k+'.pt'),v)
            del obj
            seal(root/'index'/(k+'.json'),v)
            require(read(root/'index'/(k+'.json'))==v,'index reopen')
    else:
        require(doc['kind']=='get','unknown request')
        read_index(target,index)
        for k,v in items.items():
            require(read(root/'index'/(k+'.json'))==v,'unbound gradient block')
            f=target/(k+'.pt')
            p=stage/f.name
            require(upload(p,f.read_bytes(),vectors=True)==v['sha'],'gradient return SHA')
        stream=None
    ack=dict(request_sha=hashlib.sha256(head).hexdigest(),verified=digest(items),stream=stream,
             restore=read_index(target,index))
    seal(root/(tag+'.json'),doc)
    seal(sent,ack)
    upload(dest,json.dumps(ack,sort_keys=True).encode())
    require(readback(dest)==ack,'remote cache ACK')
    seal(root/(tag+'.ack'),ack)
    seal(private()/f'logs/cache/{key}_{tag}.json',dict(seconds=time.time()-start,bytes=doc['bytes'],direction=doc['kind']))
    return True
