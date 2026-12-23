"""Disk, mount and cgroup accounting. No provisioning and no deletion."""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time
from .policy import ROOT, TMP, DATA, HOST, GIB, STO, require, read, PIN


def volume(p):
    stat=os.statvfs(p)
    return [stat.f_bavail*stat.f_frsize,stat.f_favail,p.stat().st_dev,p.stat().st_ino]


def snapshot():
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,memory.total,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True).strip().splitlines()
    require(len(gpu)==1 and gpu[0].split(',')[0]=='NVIDIA GeForce RTX 3080 Ti','dedicated device differs')
    cg=Path('/sys/fs/cgroup')
    memory={k:int(v) for k,v in (line.split() for line in (cg/'memory.stat').read_text().splitlines())}
    limit=int((cg/'memory.max').read_text())
    current=int((cg/'memory.current').read_text())
    avail=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                   if line.startswith('MemAvailable:')))*1024
    s=dict(at=time.time(),root=volume(ROOT.parent),data=volume(DATA),shm=volume(TMP.parent),
           anon=memory['anon'],shared=memory['shmem'],limit=limit,current=current,
           available=min(avail,limit-current+memory['inactive_file']),gpu=list(map(int,gpu[0].split(',')[1:])),
           host=hashlib.sha256(subprocess.check_output(['hostname'])).hexdigest(),
           container=hashlib.sha256(Path('/proc/1/stat').read_text().split()[21].encode()).hexdigest(),
           boot=hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest())
    require(s['host']==HOST and s['gpu'][1]==12288 and len({s[k][2] for k in ('root','data','shm')})==3,
            'server or mount identity')
    return s


def bind(s, origin):
    require(all(s[k][2:]==origin[k][2:] for k in ('root','data','shm')) and
            all(s[k]==origin[k] for k in ('host','boot','limit','container')), 'changed instance, boot or mount')


def forecast(states=7, passes=10, *, pt=0, standard=0, fixed=0, cache=0, extras=0, packets=True):
    # Live free bytes already exclude earlier segments, retained checkpoints and Smoke.
    # Reserve new bytes, one additional checkpoint in flight and per-pass rank data.
    require(min(states,passes,pt,standard,fixed,cache,extras)>=0,'negative forecast')
    sizes=dict(states=math.ceil(states*1.15*max(pt,50405306)),standard=math.ceil(passes*1.35*max(standard,4967828)),
               fixed=math.ceil(passes*1.35*max(fixed,1200000)),orders=passes*2*46200*4,
               runtime_logs_recovery=math.ceil(.8*GIB),cache=cache,extra=extras)
    # Packet files are in shm. Anonymous and shared charges belong to one cgroup.
    return dict(root=sum(sizes.values()),data=0,shm=(STO['packet_gib']+2)*GIB if packets else 0,items=sizes)


def gaps(s,need):
    return {k:max(0,STO[k+'_floor']*GIB+need[k]-s[k][0]) for k in ('root','data','shm')}


def admit(s,need,*,gpu=True,mem=12*GIB):
    require(not any(gaps(s,need).values()),'insufficient capacity '+str(gaps(s,need)))
    require(min(s[k][1] for k in ('root','data','shm'))>=STO['free_inodes'],'inode reserve')
    require(s['available']>=STO['free_ram']*GIB+mem+need['shm'],'cgroup reserve including packets')
    if gpu:
        require(s['gpu'][0]>=STO['min_gpu_mib'],'occupied GPU')
    return True


def windows_space(base,additional=0,gradient=False):
    import shutil
    require(shutil.disk_usage(base).free>=STO['windows_floor']*GIB+additional,'Windows floor')
    size=0
    for d in base.iterdir():
        if (d.name=='gradients')==gradient:
            size+=sum(p.stat().st_size for p in d.rglob('*') if p.is_file()) if d.is_dir() else d.stat().st_size
    require(size+additional<=STO['gradient_gib' if gradient else 'archive_gib']*GIB,'private archive cap')
    return size
