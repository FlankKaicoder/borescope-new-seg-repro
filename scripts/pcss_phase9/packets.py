"""Use the pinned CPU packet workers. Change only the ownership predicate to a P9 shm lease."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from unittest.mock import patch
from .policy import (TMP,ROOT,REPLAY,TRACK,PLAN,SOURCE,OUT,GIB,PIN,require,digest,read,seal,sha256,sync,safe_id)
from .state import profile,families


def owned(path,original):
    p=Path(path).absolute()
    require(p.parent.parent==TMP and safe_id(p.parent.name)==original['lease']
            and p.name==original['arm_id'] and p.name in ('j0','c0','c2')
            and original['protocol']==PIN and p.resolve(strict=True)==p and p.is_dir()
            and p.stat().st_dev==TMP.parent.stat().st_dev and TMP.parent.is_mount(),'P9 tmpfs scope')
    return p


def worker(spec):
    b=read(spec)['bindings']['pilot']
    owned(spec.parent.parent.parent,b)
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['PYTHONHASHSEED']==str(b['seed']),'worker scope')
    if b['seed']==142:
        from tools.pcss_phase4 import replay_packets as p
        with patch.object(p,'own_arm',owned):
            p.worker(spec)
    elif b['seed']==42:
        if b['arm_id']=='j0':
            from tools.pcss_phase3 import packets as p
        else:
            from tools.pcss_phase2 import packets as p
        with patch.object(p,'owned_arm',owned):
            p.worker(spec)
    else:
        raise ValueError('seed')


def manifest(seed,*,full=False):
    row,=[x for x in read(OUT/'HISTORY.json')['archives'] if x['seed']==seed]
    path=ROOT/f'history/{seed}'/('reference.json' if full else 'train.json')
    if full:
        require(sha256(path)==row['reference_sha'],'pinned reference')
    payload=read(path)
    require(full or set(payload)=={'inputs'},'TRAIN-only manifest')
    require(digest(payload['inputs'])==row['input_digest'] and len(payload['inputs'])==4200,'stream')
    return payload


class Packets:
    def __init__(self,out,lease,seed,arm):
        from tools.exp18.storage_assets import EpochPacketCache
        from tools.pcss_v04.train_packets import _train_index
        self.arm=arm
        self.seed=seed
        self.out=out
        self.reference=manifest(seed)
        self.index=None if arm=='J0' else _train_index()
        proj,dec=families(arm)
        key='c2' if dec else ('c0' if seed==142 and proj else 'j0')
        b=dict(arm_id=key,seed=seed,lease=lease,protocol=PIN,method=arm)
        self.root=TMP/safe_id(lease)/key
        self.root.mkdir(parents=True,exist_ok=False)
        owned(self.root,b)
        if seed==142:
            from tools.pcss_phase4 import replay_packets as p
            b['replay_summary_sha256']=REPLAY
            self.bindings=p.cached_bindings(b)
            self.replay,self.summary=p.read_marker(profile(seed)['replay_root'],REPLAY)
        elif dec:
            from tools.pcss_phase2.packets import bindings_for
            self.bindings=bindings_for(b)
        else:
            from tools.pcss_phase3.packets import packet_bindings
            self.bindings=packet_bindings(b)
        folder=self.root/'epoch_cache'
        folder.mkdir()
        self.cache=EpochPacketCache(folder,self.bindings,maximum_epoch_bytes=2*GIB)
        self.cursor=None

    def open(self,epoch):
        from tools.pcss_phase2.packets import reference,replay_fingerprint,pilot_packets
        from tools.pcss_phase3.packets import native_fingerprint,NativeCursor
        from tools.pcss_phase4 import replay_packets as p
        require(0<=epoch<200 and self.cursor is None,'previous lease busy')
        start=time.monotonic()
        if self.seed==142:
            rows=p.load_epoch(self.replay,self.summary,epoch)
            expected=[digest(p.reference_identity(self.root.name,r)) for r in rows]
            cls=p.ReplayCursor
        else:
            rows=reference(epoch)
            if self.root.name=='j0':
                expected=[native_fingerprint(r['native'],r['traces']) for r in rows]
                cls=NativeCursor
            else:
                expected=[replay_fingerprint(r,pilot_packets.SOURCE_ARM) for r in rows]
                cls=pilot_packets.PilotCursor

        def stage(folder):
            fs=os.statvfs(folder)
            require(fs.f_bavail*fs.f_frsize>=6*GIB,'shm packet headroom')
            spec=folder/'spec.json'
            args=dict(epoch=epoch,bindings=self.bindings,reference_sha256=digest(rows))
            if self.seed==142:
                args['replay_root']=str(self.replay)
            seal(spec,args)
            env=dict(os.environ,PYTHONPATH=str(SOURCE),CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED=str(self.seed),
                     PYTHONDONTWRITEBYTECODE='1')
            with (self.out/f'worker_{epoch:03}.log').open('xb') as log:
                subprocess.run([sys.executable,'-B','-u','-m','scripts.pcss_phase9.packets',str(spec)],
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            return read(folder/'prepared_index.json')
        folder,meta=self.cache.open_or_build(epoch,expected,stage=stage)
        self.cursor=cls(folder,meta,self.bindings,expected)
        self.seconds=time.monotonic()-start
        self.consumed=[]
        return self

    def take(self):
        from tools.pcss_phase4.replay_packets import prepare_packet
        from tools.pcss_v04.train_packets import adapt_prepared
        from tools.pcss_phase3.run import native_packet
        from tools.exp15.regions import inspect_regions
        raw=self.cursor.next_batch()
        aux=families(self.arm)[1]
        if self.seed==142:
            packet=prepare_packet(raw,index=self.index)
        elif aux:
            packet=adapt_prepared(raw['prepared'],index=self.index)
        else:
            packet=native_packet(raw)
            if self.arm!='J0':
                batch=raw['batch']
                groups={str(Path(f).resolve(strict=True)):self.index.train[self.index.source_for_image(f)]['group_id']
                        for f in batch['im_file']}
                packet['regions']=inspect_regions(batch,groups)
        ev=packet['evidence']
        u=self.cursor.manifest['epoch']*21+self.cursor.next_index
        check=[u,(u-1)//21+1,(u-1)%21,len(packet['native_batch']['img']),ev['native_batch_sha256'],ev['replay_trace_sha256']]
        require(self.reference['inputs'][u-1]==check and raw['native']['step']==u and
                ev['native_batch_sha256']==raw['native']['augmented_tensors_sha256'],'historical native stream drift')
        packet['identity']=dict(zip(TRACK,check,strict=True))
        self.consumed.append(digest(check))
        if aux:
            c=raw['frozen_exposure_by_class']
            require(c['5']==0 and ev['matching_sha256']==raw['matching_sha256'],'pair selection or Tip')
            packet['selected']=[c[str(k)] for k in (0,1,2,3,4,6)]
        return packet

    def close(self,boundary):
        # Smoke ends partway through E006. Unneeded packets are verified and retired as generated cache only.
        from tools.exp18.storage_v2 import verify_receipt
        c=self.cursor
        require(boundary.is_file() and c.next_index==len(self.consumed) and c.next_index>0,'boundary')
        rows=c.manifest['packets']
        require(len(rows)==21 and c.directory.parent==self.root/'epoch_cache'
                and sha256(c.directory/'manifest.json')==c.manifest_sha256,'packet ownership')
        receipt=dict(epoch=c.manifest['epoch'],manifest=c.manifest_sha256,records=rows,consumed=self.consumed,
                     worker_seconds=self.seconds,boundary=sha256(boundary),kind='A',bytes=sum(x['bytes'] for x in rows))
        stem=self.out/f"packets_{receipt['epoch']:03}"
        require(receipt['bytes']<=2*GIB,'packet ceiling')
        seal(stem.with_suffix('.intent'),receipt)
        for i,r in enumerate(rows):
            f=verify_receipt(c.directory,r)
            require(f==c.directory/f'batch_{i:03}.packet' and f.resolve(strict=True)==f and f.stat().st_nlink==1
                    and f.stat().st_dev==TMP.stat().st_dev,'unowned packet')
            f.unlink()
        sync(c.directory)
        seal(stem.with_suffix('.closed'),dict(intent=sha256(stem.with_suffix('.intent')),retired=21))
        generations,live=self.cache._live_catalog
        row=(c.directory,c.manifest,False)
        require(live==[row],'overlapping generations')
        generations[generations.index(row)]=(c.directory,c.manifest,True)
        live.clear()
        self.cursor=None


if __name__=='__main__':
    worker(Path(sys.argv[1]))
