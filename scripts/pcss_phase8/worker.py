"""Isolated child. Do not run outside a supervisor claim."""
import ctypes
import os
import signal

from tools.exp18.common import sha256,require
from .policy import ROOT,SOURCE,PIN,seed_for,quota,arm_id
from .supervise import JOBS,read,publish,gates,process_info


def main():
    require(ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0,'parent death guard')
    out=JOBS/os.environ['P8_JOB']
    require(out.resolve(strict=True)==out and out.parent==JOBS and not (out/'CLOSE.json').exists()
            and sha256(out/'CLAIM.json')==os.environ['P8_CLAIM'],'claim')
    claim=read(out/'CLAIM.json')
    task,stage=claim['task'],claim['stage']
    seed=seed_for(task)
    require(claim['supervisor']==process_info(os.getppid()) and claim['plan']==PIN
            and claim['id']==out.name and claim['reserve']==quota(task,stage)
            and claim['dependencies']==gates(task,stage) and os.environ['PYTHONHASHSEED']==str(seed)
            and sha256(SOURCE/'SOURCE.SHA256')==claim['source'] and os.environ['CUDA_VISIBLE_DEVICES']=='0',
            'unbound worker')
    signal.alarm(claim['reserve']['gpu_seconds']-10)
    os.environ['GIT_OPTIONAL_LOCKS']='0'
    from scripts.pcss_phase7.baselines.u32 import _scratch
    session=out
    if stage in ('smoke','formal'):
        session=out/arm_id(task)/'run/s01'
        session.mkdir(parents=True)
    if stage=='resume':
        from .resume import prepare
        session=prepare(out,claim)
    tal=_scratch(session)
    with tal:
        if stage=='fcheck':
            from .fcheck import historical
            summary=historical(out,claim)
        elif stage=='readout':
            from .probe import main as probe
            summary=probe(out,read(ROOT/'READOUT.json')['records'])
        elif stage=='probe':
            from .probe import main as probe
            summary=probe(out)
        elif stage=='pair':
            from .initialization import pair
            summary=pair(seed,out)
        elif stage=='early':
            from .u32 import early
            summary=early(seed,out,claim)
        elif stage=='calibrate':
            from .joint import calibrate
            summary=calibrate(out,claim)
        elif stage in ('late','off','zero'):
            from .equivalence import compare
            summary=compare(out,claim)
            require(summary['updates']==claim['reserve']['equivalence_steps'],'equivalence charge')
        elif stage in ('l1','smoke','formal','resume'):
            if task in ('A03','A04'):
                from .f50 import run_training
            else:
                from .training import run_training
            summary=run_training(out,claim)
        else:
            raise ValueError('unknown admission')
    publish(out/'RESULT.json',dict(status='PASS',task=task,stage=stage,seed=seed,summary=summary,
                                  claim=sha256(out/'CLAIM.json')))


if __name__=='__main__':
    main()
