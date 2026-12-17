"""Bounded G3-S on the frozen J0. Never grant the calibration slot from this queue."""
import fcntl
from pathlib import Path
import sys
from tools.exp18.common import require,sha256
from .policy import ROOT,SOURCE,check,quota
from .supervise import JOBS,ledger,gates,read,run,event,require_pass


def main(out):
    require(out.resolve(strict=True)==out and out.parent==ROOT and out.name.startswith('matched_'),'queue root')
    with (ROOT/'admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=[(t,s) for s in ('late','off','zero') for t in ('A01','A02')]
        pending=[]
        for task,stage in jobs:
            prior=sorted(JOBS.glob(task+'_'+stage+'_*'))
            if prior:
                require((prior[-1]/'CLOSE.json').exists(),'reconcile prior claim first')
                if read(prior[-1]/'CLOSE.json')['status']=='PASS':
                    d=require_pass(task,stage)
                    require(read(d/'CLAIM.json')['dependencies']==gates(task,stage),'reused dependencies')
                    event(out,'REUSE',task=task,stage=stage,proof=sha256(d/'RESULT.json'))
                    continue
                require(read(prior[-1]/'CLAIM.json')['source']!=sha256(SOURCE/'SOURCE.SHA256'),
                        'repair before re-entry')
            pending.append((task,stage))
        check(ledger()+[quota(t,s) for t,s in pending],{})
        for task,stage in pending:
            event(out,'PRECHECK',task=task,stage=stage)
            if not run(task,stage):
                event(out,'HOLD',task=task,stage=stage)
                raise SystemExit(1)
            event(out,'PASS',task=task,stage=stage)
        event(out,'G3_S_COMPLETE',proof=gates('A01','calibrate'))


if __name__=='__main__':
    main(Path(sys.argv[1]))
