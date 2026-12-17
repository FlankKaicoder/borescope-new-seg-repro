"""Scope the old A0 CPU producer to P8 scratch. Preserve original code and manifest pins."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from scripts.pcss_phase6b.replay_s import stream
from tools.exp18.common import require
from .policy import ROOT,SOURCE

MODULE='scripts.pcss_phase8.stream'


def launch(args,*,env,**kw):
    require(args[3:6]==['-m',MODULE,'--worker'] and env['CUDA_VISIBLE_DEVICES']=='','producer contract')
    env=dict(env,PYTHONPATH=str(SOURCE)+os.pathsep+env['PYTHONPATH'])
    return subprocess.Popen(args,env=env,**kw)


def install():
    require(stream.MODULE in ('scripts.pcss_phase6b.replay_s.stream',MODULE)
            and stream.BASE in (Path('/root/p6final_20261214'),ROOT),'replay path')
    stream.BASE,stream.MODULE=ROOT,MODULE
    stream.subprocess=SimpleNamespace(Popen=launch,PIPE=subprocess.PIPE,TimeoutExpired=subprocess.TimeoutExpired)


if __name__=='__main__':
    require(len(sys.argv)==4 and sys.argv[1]=='--worker' and os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    out=Path(sys.argv[2])
    require(out.resolve(strict=True)==out and out.is_relative_to(ROOT/'jobs'),'worker root')
    install()
    stream.main()
