"""Read-only live watcher. Reconnect to the same owner. Accept only an authenticated closure."""
import json
import re
import sys
import time
from scripts.pcss_phase6b.remote import remote
from .delivery import PY
from .mirror import mirror
from .policy import ARMS
from tools.exp18.common import require

STATUS=r"""
from pathlib import Path
import json,time
root=Path('/root/p8_20261218/jobs')/job
assert root.resolve(strict=True)==root
def get(key):
    p=root/(key+'.json')
    return json.loads(p.read_bytes()) if p.exists() else {}
claim=get('CLAIM')
pulse=get('HEARTBEAT')
close=get('CLOSE')
phase='RUNNING'
def alive(who):
    try:
        fields=Path('/proc',str(who['pid']),'stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==who['start']
    except FileNotFoundError:
        return False
now=time.time()
if close:
    phase=close['status']
elif now-pulse.get('wall',claim['started'])>300:
    phase='STALE' if alive(claim['supervisor']) and pulse and alive(pulse) else 'ORPHAN'
elif now-claim['started']>claim['reserve']['gpu_seconds']:
    phase='OVERDUE'
elif now-(root/'stdout').stat().st_mtime>900:
    phase='STALLED'
usage=pulse.get('usage',claim['entry'])
arm='j0' if job.startswith('A') else 'j1'
path=root/arm/'epochs.jsonl'
if claim['stage']=='resume':
    path=root.parent/(claim['task']+'_formal_01')/arm/'epochs.jsonl'
epoch=0
if path.is_file():
    raw=path.read_bytes().splitlines(keepends=True)
    epoch=sum(line.endswith(b'\n') for line in raw)
print(json.dumps(dict(phase=phase,epoch=epoch,free_mib=usage['gpu_free'],
                      root_mib=usage['root'][0]//2**20,anon_mib=usage['anon']//2**20,
                      elapsed=int(now-claim['started']),heartbeat_age=int(now-pulse.get('wall',now)))))
"""


def status(job):
    require(re.fullmatch(r'(A0[1-4]|[BC]0[12])_(early|pair|late|off|zero|calibrate|l1|smoke|formal|resume)_[0-9]{2}',
                         job),'watcher owner')
    return json.loads(remote(f"CUDA_VISIBLE_DEVICES='' {PY} -B -",('job='+repr(job)+'\n'+STATUS).encode()))


def follow(job):
    failures=0
    last=0
    while True:
        try:
            s=status(job)
            failures=0
        except (RuntimeError,OSError) as ex:
            if failures>=6:
                raise
            print('RECONNECT',job,failures+1,flush=True)
            time.sleep(min(60,5*2**failures))
            failures+=1
            continue
        if time.monotonic()-last>=300 or s['phase']!='RUNNING' or not last:
            print(job,s,flush=True)
            last=time.monotonic()
        if s['phase']!='RUNNING':
            jobs=mirror()
            record,=[r for r in jobs['rows'] if r['job']==job]
            require(record['status']==s['phase']=='PASS','inspect before any new claim')
            return
        time.sleep(60 if job.split('_')[1] in ('formal','resume') else 18)


if __name__=='__main__':
    follow(*sys.argv[1:])
