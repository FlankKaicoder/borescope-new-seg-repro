"""Immutable inputs and atomic evidence. Importing this module never initializes CUDA."""
from pathlib import Path, PurePosixPath
import json
import math
import os
import re
import time
from tools.exp18.common import require, digest, sha256, write_json_exclusive

SOURCE = Path(__file__).resolve().parents[2]
RemotePath = Path if os.name=='posix' else PurePosixPath
ROOT = RemotePath('/root/p9_20261223')
TMP = RemotePath('/dev/shm/p9_20261223')
DATA = RemotePath('/root/autodl-tmp')
PY = DATA/'borescope-new-seg-repro/.venv/bin/python'
OUT = SOURCE/'results/pcss_phase9'
GIB = 1 << 30
HOST = '736d9e8dbde0e05c5b8e22c26eb5a78abffb9722bd0330c1852495bfb42b968f'
REPLAY = 'd6dd6f8048307787485af95731578e5c6a8f5b94063c1097762318e2af51b887'
INIT = '898e818b36b43cbdbfa8c7d73a117a0091fb6b47422356d8d8cd2f216e54fc8e'
BRANCH = 'codex/pcss-phase9-yolo11-final-study'


def private():
    return Path(os.environ['P9_ARCH']).resolve(strict=True)


def read(p):
    return json.loads(Path(p).read_bytes())


def sync(p):
    if os.name == 'posix':
        fd = os.open(p, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def seal(p, data):
    if p.exists():
        require(read(p) == data, 'immutable receipt differs '+str(p))
    else:
        write_json_exclusive(p, data)
        sync(p.parent)
    return sha256(p)


def latest(p, data):
    # Only a recoverable status view. Claims and permanent evidence always use seal.
    q = p.with_name(p.name+'.'+str(os.getpid())+'.'+str(time.time_ns())+'.tmp')
    write_json_exclusive(q, data)
    os.replace(q, p)
    sync(p.parent)


def safe_id(name):
    require(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}', name), 'unsafe name')
    return name


def config(n):
    return read(SOURCE/'configs/pcss_phase9'/(n+'.json'))


# The v1.1 digest must reproduce the original bytes, including two retired time fields.
PLAN, MATRIX, ARCHIVED_BUDGET, CAL, STO = (config(k) for k in ('protocol','matrix','budget','calibration','storage_policy'))
PIN = digest([PLAN, MATRIX, ARCHIVED_BUDGET, CAL, STO])
OPS = config('operations_v2')
OPS_PIN = digest(OPS)
require(OPS_PIN=='0144c6cc6af425244a4272474ad990ce613202210baea251d15528f77646698c'
        and PIN==OPS['science_protocol'],'unapproved science or operations revision')
LIMITS = {k:ARCHIVED_BUDGET[k] for k in OPS['hard_counters']}
require(len(LIMITS)==11 and set(ARCHIVED_BUDGET)-LIMITS.keys()=={'gpu_seconds','paid_seconds'},
        'only elapsed-time limits can be retired')
ARMS = MATRIX['order']
TRACK = ('step','epoch','batch_index','images','native_batch_sha256','trace_sha256')
NUMERIC = (*TRACK,'lr','loss','yolo_loss','native_loss_parts','amp_scale','amp_skips',
           'adamw_calls','ema_updates','preclip','postclip','proto_cv2')
HEADS = ('region_projection.', 'pcss_decoder.')


def point(step, epochs=200, *, legacy=False):
    from tools.exp18.schedule import point as old
    r = old(step, epochs)
    require(epochs == 200, 'H200')
    if not legacy:
        lr = PLAN['lr0']*((1-(r['epoch']-1)/200)*.99+.01)
        if step <= 63:
            import numpy as np
            lr = float(np.interp(step-1,[0,63],[0.,lr]))
        r.update(lr=[lr]*3, betas=PLAN['betas'][:])
    return r


def check():
    require(len(ARMS)==len(set(ARMS))==12 and
            set(ARMS)=={f'{arm}_{s}' for arm in MATRIX['arms'] for s in (42,142)}, 'roster')
    require(12*21*200==LIMITS['formal'] and 2*105+12*107+4*105==1914<=LIMITS['engineering']
            and sum(LIMITS[k] for k in ('formal','engineering','replay'))==LIMITS['physical']==55420
            and 12*40*4==LIMITS['val'] and LIMITS['val']+LIMITS['history_val']+LIMITS['repair_val']==LIMITS['all_val']==2019
            and len(CAL['states'])*2*CAL['max_per_state']==LIMITS['combinations']==140
            and 140*11==LIMITS['virtual']==1540 and len(set(PLAN['observations']))*10==LIMITS['diagnostics']==110,
            'nonfungible caps')
    result = {}
    for legacy in (True, False):
        rows = [point(i,legacy=legacy) for i in range(1,4201)]
        if not legacy:
            require(rows[0]['lr']==[0.]*3 and sum(r['lr'][0]>0 for r in rows)==4199, 'warmup')
            for i,r in enumerate(rows):
                reference = .000909*(1-.99*(i//21)/200)*min(i/63,1)
                require(all(abs(v-reference)<4e-19 for v in r['lr']) and r['betas']==[.9,.999], 'schedule')
        result['legacy' if legacy else 'opt'] = dict(
            sum_weight_lr=math.fsum(r['lr'][0] for r in rows),
            decay_product=math.prod(1-r['lr'][0]*.0005 for r in rows),
            inputs=sum(r['images'] for r in rows),
            landmarks=[rows[i-1] for i in [1,63,64,105,106,4200]],
            sha=digest([{k:r[k] for k in ('step','lr','betas','weight_decay','accumulate')} for r in rows]))
    return dict(protocol=PIN, schedules=result, caps=ARCHIVED_BUDGET)


if __name__ == '__main__':
    print(seal(OUT/'PROTOCOL.json', check()))
