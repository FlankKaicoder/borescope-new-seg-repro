"""Freeze group assignment independently of predictions and verify historical endpoints."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from scripts.pcss_phase7.a04 import bootstrap, run
from scripts.pcss_phase6b.p00.archive import save_once, encoded
from scripts.pcss_phase6b.analysis import common as c

OUT = c.BASE/'results/pcss_phase8/evaluation'
TASKS = ('B02','R01','F01','F02','F03','F04')
SEED = 20261213


def folds(table):
    gt, groups, _, keys = table
    counts = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    for image, group in groups.items():
        counts[group][0] += 1
    for image, i in keys:
        counts[groups[image]][1] += 1
        counts[groups[image]][2+gt[image][i]] += 1
    total = np.sum(list(counts.values()), axis=0)
    c.require(len(counts)==89 and total[:2].tolist()==[154,296] and total.min()>0, 'VAL group support')
    def tie(item):
        return hashlib.sha256(f'{SEED}:{item}'.encode()).digest()
    def order(g):
        row = counts[g]
        return (-float((row[2:]/total[2:]).sum()), -row[0], -row[1], tie(g))
    loads = np.zeros((5,9),dtype=np.int64)
    plan = {}
    for g in sorted(counts, key=order):
        def cost(i):
            a = loads.copy()
            a[i] += counts[g]
            return (float(np.square((a-total/5)/total).sum()), tie(f'{g}:{i}'))
        chosen = min(range(5), key=cost)
        loads[chosen] += counts[g]
        plan[g] = chosen
    c.require(np.array_equal(loads.sum(0),total) and loads[:,:2].min()>0, 'fold imbalance')
    return plan, loads.tolist()


def save(path, obj):
    raw = encoded(obj)
    if path.exists():
        c.require(path.read_bytes()==raw, 'frozen output changed')
    else:
        save_once(path,raw)


def freeze(table,private):
    plan,support = folds(table)
    assignments = private/'folds.json'
    save(assignments,plan)
    _,grid = bootstrap.sample_plan(table)
    save(OUT/'FOLDS.json',dict(seed=SEED,gt=c.GT_SHA,folds_sha256=c.sha256(assignments),
         bootstrap_counts_sha256=hashlib.sha256(grid.astype('<i8').tobytes()).hexdigest(),
         support_columns=['images','GT',*c.LABELS], support=support,
         groups=[list(plan.values()).count(i) for i in range(5)]))


def verify(task,p7,gt,private):
    formal = c.BASE/'results/pcss_phase7'/task.lower()/'formal01'
    seal = c.read(formal/'REPLAY.json')
    pin = c.read(formal/'RESULT.json')['done']
    c.require(pin==seal['done'][task] and seal['gt']==c.GT_SHA, 'historical pin')
    arm = p7/task
    dest = private/task
    dest.mkdir(exist_ok=False)
    data = run.process((task,arm/'input01',gt,dest,pin,arm/'order01'))
    c.require({k:len(rows) for k,rows in data.items()}==seal['sizes'], 'incomplete readback')
    table = c.load_gt_rows(gt)
    selected = []
    for row in data['identities']:
        if not row['sample'] or row['role']!='MASTER':
            continue
        stem = '{task}_{role}_{epoch:03d}'.format(**row)
        sample = bootstrap.read_sample(dest/(stem+'.npz'),row['sample'])
        matrix = bootstrap.resample(*bootstrap.prepare(sample,table))
        valid = np.isfinite(matrix[1:2001,0,:2,0]).sum(0).tolist()
        c.require(valid==[1740,1995], 'missing-class convention')
        with np.load(arm/'input01'/'predictions'/f"{row['epoch']:03d}_MASTER.npz",allow_pickle=False) as z:
            for i,domain in enumerate(('mask','box')):
                ap=z['ap_'+domain]
                c.require(abs(matrix[0,i,0,0]-ap.mean())<=1e-12 and
                          abs(matrix[0,i,1,0]-np.delete(ap,5,axis=0).mean())<=1e-12,'AP replay')
        with (dest/(stem+'_group.npy')).open('xb') as f:
            np.save(f,matrix,allow_pickle=False)
        selected.append(dict(epoch=row['epoch'],best=row['best'],last=row['last'],
                             mask=float(matrix[0,0,0,0]),valid=valid))
    for key,rows in data.items():
        c.csv_out(dest/(key+'.csv'),rows)
    save(OUT/(task+'.json'),dict(task=task,done=pin,fields=seal['sizes'],master=selected,
        evaluator=seal['evaluator'],historical_inference=0,status='PASS_H4_AP'))
    print(task,selected,flush=True)


if __name__ == '__main__':
    p7 = Path(os.environ['P7_ARCH'])
    gt = p7.parent/'pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv'
    private = Path(os.environ['P8_ARCH'])/'evaluation'
    private.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    freeze(c.load_gt_rows(gt),private)
    for t in TASKS:
        if not (OUT/(t+'.json')).exists():
            verify(t,p7,gt,private)
