"""Independently archive private probe readouts and report group and ROI statistics."""
import csv
import io
import json
import os
from pathlib import Path
import hashlib
import tarfile
from statistics import mean

from scripts.pcss_phase6b.remote import run
from .mirror import mirror
from .probe import STATES
from .evaluate import save
from tools.exp18.common import sha256,require


def report(new=False):
    key='HISTORY_readout_' if new else 'HISTORY_probe_'
    records=json.loads((Path(os.environ['P8_ARCH'])/'READOUT.json').read_bytes())['records'] if new else STATES
    book=mirror()
    passed,=[r for r in book['rows'] if r['job'].startswith(key) and r['status']=='PASS']
    job=passed['job']
    private=Path(os.environ['P8_ARCH'])/'ledger'/job
    summary=json.loads((private/'RESULT.json').read_bytes())['summary']
    require(summary['states']==len(records) and summary['updates']==summary['eval']==0,'probe scope')
    tags=[f"{r['task']}_E{r['epoch']:03d}" for r in records]
    files=['split.csv','coverage.csv','stdout','stderr','events.jsonl','CLOSE.json','RESULT.json','CLAIM.json']
    for t in tags:
        files.extend([t+'.json',t+'_L16.csv',t+'_cv2.csv'])
    cmd=f'cd /root/p8_20261218/jobs/{job}\n'
    names=' '.join(files)
    pins={q[66:]:q[:64] for q in run(cmd+'sha256sum '+names).decode().splitlines()}
    archive=private/'readout.tar.gz'
    if not archive.exists():
        content=run(cmd+'tar -czf - -- '+names)
        with archive.open('xb') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
    raw={}
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            require(member.isfile() and member.name in files and member.name not in raw,'stream member')
            b=tar.extractfile(member).read()
            require(hashlib.sha256(b).hexdigest()==pins[member.name],'digest')
            raw[member.name]=b
    require(sorted(raw)==sorted(files) and pins['RESULT.json']==passed['receipt'],'probe archive')
    combined={}
    for key,r in zip(tags,records,strict=True):
        doc=json.loads(raw[key+'.json'])
        require(doc['model']==r and doc['scores']==summary['scores'][key],'source identity')
        combined[key]={}
        for layer,x in doc['scores'].items():
            rows=list(csv.DictReader(io.StringIO(raw[key+'_'+layer+'.csv'].decode('utf-8-sig'))))
            require(len(rows)==248 and all(v['side']=='holdout' for v in rows),'held sample')
            groups=set(v['group'] for v in rows)
            require(len(groups)==x['groups']==126,'group count')
            if x.get('iou') is not None:
                for name in ('iou','dice','region_correct'):
                    a=mean(float(v[name]) for v in rows)
                    b=mean(mean(float(v[name]) for v in rows if v['group']==g) for g in groups)
                    require(abs(a-x[name])<1e-12 and abs(b-x['group_'+name])<1e-12,'held metric')
                f1=[]
                for k in range(7):
                    tp=sum(int(v['cls'])==int(v['guess'])==k for v in rows)
                    den=sum((int(v['cls'])==k)+(int(v['guess'])==k) for v in rows)
                    f1.append(2*tp/max(den,1))
                require(abs(mean(f1)-x['region_macro_f1'])<1e-12,'F1')
            combined[key][layer]=x
    output=Path('results/pcss_phase8/probe').absolute()
    output.mkdir(exist_ok=True)
    save(output/('matched.json' if new else 'historical.json'),dict(status='PASS_TRAIN_READOUT',archive=sha256(archive),receipt=passed,
             states=combined,inputs=len(records),updates=0,val=0,fit_groups=506,holdout_groups=126))
    for t in tags:
        print(t,[(round(x.get('region_macro_f1',0),4),round(x.get('iou',0),4)) for x in combined[t].values()])


if __name__=='__main__':
    report()
