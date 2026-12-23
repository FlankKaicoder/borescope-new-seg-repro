"""Linux, CPU only. Exercise fork/SCM_RIGHTS inside a longer, isolated namespace."""
import json
import os
import time
import tempfile
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
from .policy import ROOT, require


def send(channel):
    from multiprocessing.reduction import DupFd
    with open(os.devnull,'rb') as src:
        channel.send(DupFd(src.fileno()))
        channel.send((mp.util.get_temp_dir(),channel.recv()))


def check():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    from . import training,worker_entry
    from .queue import graph
    from .recovery import math_id
    require(not training.torch.cuda.is_initialized(),'unexpected CUDA')
    names=[node+'_'+'9'*19 for node in graph()['nodes']]
    paths=[worker_entry.socket_root(ROOT/'jobs'/n) for n in names]
    ctx=mp.get_context('fork')
    with tempfile.TemporaryDirectory(dir=ROOT/'admission',prefix='p') as d:
        fixture=Path(d)
        job=fixture/'jobs'/max(names,key=len)
        job.mkdir(parents=True)
        with patch.object(worker_entry,'ROOT',fixture):
            worker_entry.pin_ipc(job)
        out=job/'run'
        out.mkdir()
        workers=[]
        for _ in range(2):
            parent,child=ctx.Pipe()
            p=ctx.Process(target=send,args=(child,))
            p.start()
            child.close()
            workers.append((parent,p))
        for parent,p in workers:
            require(parent.poll(15),'no descriptor')
            with os.fdopen(parent.recv().detach(),'rb') as f:
                require(f.read(1)==b'','wrong data')
            parent.send('ok')
            require(parent.poll(10) and parent.recv()==(str(out),'ok'),'fork IPC route')
            parent.close()
            p.join(10)
            require(p.exitcode==0,'child exit')
        require(not list(out.iterdir()),'unclosed socket')
        print(json.dumps(dict(nodes=len(paths),max_length=max(len(os.fsencode(r+'/listener-abcdefgh')) for r in paths),
                              probe_length=len(bytes(out/'listener-abcdefgh')),transfers=len(workers),
                              math=math_id(),at=time.time())))


if __name__=='__main__':
    check()
