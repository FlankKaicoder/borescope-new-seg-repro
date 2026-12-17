"""Accept two closed TRAIN streams, freeze calibration IDs before measuring gradients."""
import json
import os
import hashlib
from pathlib import Path
from collections import Counter

from scripts.pcss_phase6b.remote import run
from tools.exp18.common import require,digest,sha256
from .evaluate import save
from .policy import RULES,ROOT

DIRS={42:'replay42_02',142:'replay142_01'}
OUT=Path('results/pcss_phase8/replay').absolute()


def batches(rows,epoch):
    block=rows[epoch*21:(epoch+1)*21]
    require(len(block)==21,'epoch')
    positive=sorted((r for r in block if r['anchors']>0),key=lambda r:(r['anchors'],r['step']))
    if len(positive)<3:
        return dict(status='MISSING',epoch=epoch)
    # Discrete ranks, ties broken by the earlier update. Round halfway up, reserve distinct slots.
    n=len(positive)
    idx=[]
    for q in (1,2,3):
        target=(q*(n-1)+2)//4
        idx.append(min((i for i in range(n) if i not in idx),key=lambda i:(abs(i-target),i)))
    regular=[positive[i]['step'] for i in idx]
    stress=min((r for r in block if r['step'] not in regular),
               key=lambda r:(-r['relations'],-r['valid'],r['step']))
    return dict(status='FROZEN',epoch=epoch,regular=regular,stress=stress['step'])


def accept(seed):
    task=DIRS[seed]
    private=Path(os.environ['P8_ARCH'])/'replay'/task
    private.mkdir(parents=True,exist_ok=True)
    def receive(name):
        p=private/name
        b=run(f'cd {ROOT.as_posix()}/{task} && test -f DONE.json && cat {name}')
        if not p.exists():
            with p.open('xb') as f:
                f.write(b)
        require(p.read_bytes()==b,'copy differs')
        return p
    outcome=receive('DONE.json')
    ledger=receive('BATCHES.jsonl')
    exposure=receive('EXPOSURE.json')
    doc=json.loads(outcome.read_bytes())
    require(doc['status']=='PASS_G2' and doc['seed']==seed and doc['ledger']==sha256(ledger),'replay receipt')
    rows=[json.loads(x) for x in ledger.read_bytes().splitlines()]
    p7=Path(os.environ['P7_ARCH'])/('B02' if seed==42 else 'R01')/'input01/steps.jsonl'
    old=[json.loads(x) for x in p7.read_bytes().splitlines()]
    require(len(rows)==len(old)==doc['batches']==4200,'length')
    totals=Counter()
    summary=[]
    for i,(r,v) in enumerate(zip(rows,old,strict=True),1):
        batch=28 if i%21==0 else 32
        native=r.pop('tensors')
        h=hashlib.sha256()
        for key in ('img','cls','bboxes','masks','sem_masks','batch_idx'):
            h.update(key.encode())
            h.update(native[key]['bytes_sha256'].encode())
        require(h.hexdigest()==r['native'],'tensor fingerprint')
        require(set(native)=={'img','cls','bboxes','masks','sem_masks','batch_idx'} and
                native['img']['shape']==[batch,3,640,640] and native['cls']['shape'][0]==r['instances']
                and r['native']==v['native_batch_sha256'] and r['source']==v['trace_sha256']
                and r['step']==i==v['step'] and len(v['sources'])==batch*(4 if i<=3990 else 1),'native stream')
        require(0<=r['anchors']==sum(r['active_class'])<=r['valid']<=r['instances']
                and r['relations']>=r['positives'] and len(r['identity'])==64,'region stream')
        for key in ('instances','valid','anchors','relations','positives','repeats'):
            totals[key]+=r[key]
        if i<=3990:
            s=v['sources']
            mosaics=[len(set(s[j:j+4])) for j in range(0,len(s),4)]
            totals['repeated_mosaics']+=sum(n<4 for n in mosaics)
            totals['all_same']+=mosaics.count(1)
            totals['mosaics']+=len(mosaics)
        summary.append(r)
    require(digest(summary)==doc['digest'] and all(totals[k]==v for k,v in doc['totals'].items())
            and totals['mosaics']==126920 and totals['all_same']=={42:238,142:224}[seed],'totals')
    by_instance=json.loads(exposure.read_bytes())['counts']
    require(sum(v[-1] for v in by_instance)==totals['valid'] and
            sum(v[-1] for v in by_instance if v[-2]=='active')==totals['anchors'],'exposure accounting')
    selected=[batches(rows,e) for e in RULES['calibration']['epochs']]
    result=dict(seed=seed,receipt=sha256(outcome),ledger=sha256(ledger),exposure=sha256(exposure),
                counts=dict(totals),inactive_batches=sum(r['anchors']==0 for r in rows),
                vanished_fraction=1-totals['valid']/totals['instances'],peak=doc['peak_steps'],
                choices=selected,calibration_eligible=all(r['status']=='FROZEN' for r in selected))
    save(OUT/f'seed{seed}.json',result)
    return result


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for seed in DIRS:
        print(accept(seed),flush=True)
