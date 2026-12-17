"""Replay the two-seed coefficient and virtual descent rules from sealed TRAIN observations."""
import json
import os
from pathlib import Path
from copy import deepcopy
from scripts.pcss_phase6b.remote import run
from tools.exp18.common import sha256,require,digest
from .calibration import SEEDS,coefficient,estimate,ramp,DOMAINS
from .decision import OUT,read
from .paired import csv_write
from .evaluate import save
from .mirror import mirror

BASE=Path(os.environ['P8_ARCH'])


def verify():
    ledger=mirror()
    passed,=[r for r in ledger['rows'] if r['job'].startswith('A01_calibrate_') and r['status']=='PASS']
    job=passed['job']
    folder=BASE/'ledger'/job
    summary=read(folder/'RESULT.json')['summary']
    require(summary['inputs']['decision']==sha256(OUT/'INITIALIZATION_DECISION.json') and
            summary['status']=='PASS_G3_C','J0')
    def collect(key):
        path=folder/key
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            data=run(f'cd /root/p8_20261218/jobs/{job} && sha256sum {key} && cat {key}')
            meta,raw=data.split(b'\n',1)
            import hashlib
            require(hashlib.sha256(raw).hexdigest()==meta.decode().split()[0],'transfer')
            with path.open('xb') as f:
                f.write(raw)
        return read(path)
    raw={s:collect(f'seed{s}/OBSERVATIONS.json') for s in SEEDS}
    batches={s:read(OUT/'replay'/f'seed{s}.json')['choices'] for s in SEEDS}
    observed=[v for s in SEEDS for v in raw[s]['rows']]
    require(summary==collect('LAMBDA.json') and
            coefficient(batches,observed)==summary['initial']==collect('LAMBDA0.json') and
            summary['projections']=={str(s):r['projection'] for s,r in raw.items()},'initial lambda')
    reports=[]
    public=OUT/'calibration'
    public.mkdir(parents=True,exist_ok=True)
    for index in range(1+int(summary['halved'])):
        d=collect(f'MEASURED{index}.json')
        require(d['calls']==224+index*112,'call count')
        rows=d['rows']
        for old,new in zip(observed,rows,strict=True):
            check=deepcopy(new)
            y,j=check.pop('original'),check.pop('joint')
            require(len(j)==index+1,'joint count')
            for key,field in check['domains'].items():
                base=field.pop('D0')
                values=field.pop('D1')
                require(base==y['D'][key] and values==[a['D'][key] for a in j]
                        and field.pop('absolute_loss')==[base-v for v in values],'D fidelity')
            require(check==old,'unaltered gradient observation')
        trial=estimate(batches,rows,index,summary['initial']['lambda0']/2**index)
        require(trial==collect(f'TRIAL{index}.json'),'thresholds')
        reports.append(trial)
    require(reports[-1]['status']=='PASS' and reports[-1]['coefficient']==summary['coefficient']
            and digest(rows)==summary['results'] and digest(reports)==summary['decisions']
            and d['calls']==summary['virtual_steps']==passed['spent']['virtual_steps']
            and passed['spent']['calibration']==len(rows)==112,'final calibration receipt')
    flat=[]
    for row in rows:
        for k in DOMAINS:
            field=row['domains'][k]
            step=row['step']
            level=summary['coefficient']*ramp(step)
            value=field['D1'][-1]
            base=field['D0']
            flat.append(dict(seed=row['seed'],mode=row['mode'],epoch=row['epoch'],step=step,domain=k,
                stress=any(x['stress']==step for x in batches[row['seed']]),scale=row['scale'],
                native=field['native_norm'],aux=field['supcon_norm'],cosine=field['cosine'],
                scaled_ratio=level*field['supcon_norm']/field['native_norm'],
                native_density=field['native_density'],aux_density=field['supcon_density'],
                native_clip=row['original']['clip'],combined_clip=row['joint'][-1]['clip'],
                D0=base,D1=value,absolute=base-value,relative=(base-value)/base if base>1.e-12 else None,
                proto_D0=row['original']['D']['proto'],proto_D1=row['joint'][-1]['D']['proto']))
    csv_write(public/'GRADIENTS.csv',flat)
    save(public/'G3_C.json',dict(summary=summary,decisions=reports,receipt=passed,
                                table=sha256(public/'GRADIENTS.csv'),minimum_margin=min(x['margin'] for x in observed)))
    print('G3_C',summary['initial'],summary['coefficient'],summary['virtual_steps'],len(flat))


if __name__=='__main__':
    verify()
