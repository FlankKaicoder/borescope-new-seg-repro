"""Linux worker launcher. Keep multiprocessing FD sockets in the private run root."""
from pathlib import Path
import os
import sys
from .policy import ROOT, require, safe_id


def socket_root(job):
    require(job==ROOT/'jobs'/safe_id(job.name),'foreign IPC namespace')
    out=job/'run'
    # Linux sockaddr_un.sun_path includes its terminating zero byte.
    require(len(os.fsencode(str(out/'listener-abcdefgh')))<108,'FD listener path too long')
    return str(out)


def pin_ipc(job):
    import multiprocessing as mp
    from multiprocessing import util
    require(job.resolve(strict=True)==job and not os.path.lexists(job/'run'),'worker ownership')
    current=mp.current_process()
    require('tempdir' not in current._config,'unexpected existing IPC owner')
    # training.run exclusively creates this directory before any data loader.
    # Only multiprocessing uses this setting. TMPDIR, file I/O and RNG are unchanged.
    current._config['tempdir']=socket_root(job)
    require(util.get_temp_dir()==str(job/'run'),'multiprocessing IPC binding')


if __name__=='__main__':
    from .training import run
    path=Path(sys.argv[1])
    pin_ipc(path)
    run(path)
