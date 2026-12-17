"""Recompute Phase 8 MASTER and EMA endpoints using native confidence ordering."""
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import shlex
import numpy as np
from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.analysis.native_order import (
    NATIVE, ROLES, read, safe, sha, sha256, check, require, outdir, save_json, validate)
from .evaluate import c,run,save,bootstrap
from .policy import ARMS,arm_id
from .decision import OUT,summarize
from .delivery import PY,BASE


def capture(root, pin, dest, python):
    require(sha256(safe(root/"DONE.json"))==pin, "DONE binding")
    count=read(root/"DONE.json")["val_passes"]//4
    require(count in (1,10,40), "Stage")
    arrays, records = {}, {}
    for epoch in range(5,count*5+1,5):
        for role in ROLES:
            key=f"{epoch:03d}_{role}"
            path=safe(root/"predictions"/(key+".npz"))
            with np.load(path,allow_pickle=False) as z:
                scores=np.concatenate([z[f"{i:03d}_conf"] for i in range(154)])
            require(scores.dtype in (np.dtype('<f4'),np.dtype('<f8')) and scores.ndim==1 and len(scores)<=46200,"Score schema")
            arrays[key]=scores
            records[key]=dict(file=sha256(path),scores=sha(scores),n=len(scores))
    buf=io.BytesIO()
    np.savez(buf,**arrays)
    data=remote.remote("CUDA_VISIBLE_DEVICES='' "+shlex.join([python,"-B","-c",NATIVE]),buf.getvalue())
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        require(z.files==list(arrays),"Stream list")
        for key,scores in arrays.items():
            idx=z[key]
            check(scores,idx)
            records[key].update(order=sha(idx),different=int((idx!=np.argsort(-scores)).sum()))
    outdir(dest)
    with (dest/"orders.npz").open("xb") as f:
        f.write(data)
    save_json(dest/"orders.json",dict(done=pin,orders=sha256(dest/"orders.npz"),streams=records,
              local=np.__version__,native="2.3.2",code=hashlib.sha256(NATIVE.encode()).hexdigest()))
    print("orders",len(records),sha256(dest/"orders.json"),flush=True)


def main(t):
    require(t in ARMS,'authorized task')
    n=ARMS[t]['epochs']
    public=OUT/t/'formal'
    sealed=read(public/'ARCHIVE.json')
    pkg=BASE/'packages'/sealed['job']
    source=pkg/'restored'/arm_id(t)
    require(sealed==read(pkg/'VERIFIED.json') and sealed['status']=='VERIFIED' and
            sha256(pkg/'MANIFEST.json')==sealed['inventory'],'archive')
    manifest=read(pkg/'MANIFEST.json')
    for k,row in manifest.items():
        if k.startswith(arm_id(t)+'/') and not k.endswith('.pt'):
            require(sha256(pkg/'restored'/k)==row[0],'source drift')
    pin=sha256(source/'DONE.json')
    gt=Path(os.environ['P7_ARCH']).parent/'pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv'
    table=c.load_gt_rows(gt)
    dest=BASE/'formal'/t
    dest.mkdir(parents=True,exist_ok=True)
    order=dest/'order01'
    if not order.exists():
        capture(source,pin,order,PY)
    tie=validate(order,pin,n//5)
    stats=dest/'evaluation'
    if not stats.exists():
        stage=next(dest/f'offline{i}' for i in range(1,5) if not (dest/f'offline{i}').exists())
        stage.mkdir()
        data=run.process((t,source,gt,stage,pin,order))
        for k,rows in data.items():
            c.csv_out(stage/(k+'.csv'),rows)
        for r in data['identities']:
            if r['role']!='MASTER' or not r['sample']:
                continue
            name=f"{t}_MASTER_{r['epoch']:03}"
            sample=bootstrap.read_sample(stage/(name+'.npz'),r['sample'])
            matrix=bootstrap.resample(*bootstrap.prepare(sample,table))
            valid=np.isfinite(matrix[1:2001,0,:2,0]).sum(0).tolist()
            require(valid==[1740,1995],'class support')
            with np.load(source/'predictions'/f"{r['epoch']:03}_MASTER.npz",allow_pickle=False) as z:
                for i,domain in enumerate(('mask','box')):
                    ap=z['ap_'+domain]
                    require(abs(matrix[0,i,0,0]-ap.mean())<=1e-12 and
                            abs(matrix[0,i,1,0]-np.delete(ap,5,axis=0).mean())<=1e-12,'bootstrap identity')
            with (stage/(name+'_group.npy')).open('xb') as f:
                np.save(f,matrix,allow_pickle=False)
        require(len(data['identities'])==n//5*2 and len(data['native'])==n//5*4,'evaluation counts')
        require(stage.resolve().parent==dest.resolve() and stats.parent==dest and not stats.exists(),'promotion')
        stage.rename(stats)
    result=summarize(stats/'aps.csv')
    require(result['best_epoch']==sealed['best']['MASTER'],'selection')
    save(public/'REPLAY.json',dict(status='PASS_G8',archive=sealed['sha256'],done=pin,aps=result['pin'],
        tie=tie,master={k:v for k,v in result.items() if k not in ('trace','pin')},evaluations=n//5*4,
        predictions=n//5*2,outputs={p.name:sha256(p) for p in sorted(stats.glob('*.csv'))}))
    print('REPLAYED',t,result['best_epoch'],result['best'])


if __name__=='__main__':
    main(*sys.argv[1:])
