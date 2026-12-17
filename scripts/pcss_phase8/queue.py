"""Single-card admission only. Stop at capacity/archives; never allocate formal slots here."""
import fcntl
import os
from pathlib import Path
import time
from tools.exp18.common import sha256,require
from .policy import ROOT,SOURCE
from .supervise import JOBS,read,run,event,require_pass


def queue(out):
    require(out.parent==ROOT and out.resolve(strict=True)==out and out.name.startswith('admit_'),'queue folder')
    with (ROOT/'admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for seed,path in [(42,'replay42_02'),(142,'replay142_01')]:
            proof=read(ROOT/'admission'/f'seed{seed}.json')
            require(proof['seed']==seed and proof['receipt']==sha256(ROOT/path/'DONE.json')
                    and proof['ledger']==sha256(ROOT/path/'BATCHES.jsonl') and
                    proof['exposure']==sha256(ROOT/path/'EXPOSURE.json'),'Windows confirmation')
        for task,stage in [('A01','pair'),('A02','pair'),('A01','early'),('A02','early'),
                           ('A01','l1'),('A01','smoke')]:
            prior=sorted(JOBS.glob(task+'_'+stage+'_*'))
            if prior and (prior[-1]/'CLOSE.json').exists() and read(prior[-1]/'CLOSE.json')['status']=='PASS':
                d=require_pass(task,stage)
                event(out,'REUSE',task=task,stage=stage,receipt=sha256(d/'RESULT.json'))
                continue
            if prior:
                require(read(prior[-1]/'CLAIM.json')['source']!=sha256(SOURCE/'SOURCE.SHA256'),
                        'repair required before another attempt')
            event(out,'PRECHECK',task=task,stage=stage)
            if not run(task,stage):
                event(out,'HOLD',task=task,stage=stage)
                raise SystemExit(1)
            event(out,'PASS',task=task,stage=stage)
        event(out,'ARCHIVE_REQUIRED',task='A01',stage='smoke')


if __name__=='__main__':
    import sys
    queue(Path(sys.argv[1]))
