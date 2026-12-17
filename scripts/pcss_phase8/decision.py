"""One-time H200 rule. Read only historical B02/R01 and new A01/A02 MASTER traces."""
from pathlib import Path
import csv
import json
import os
from statistics import mean
from tools.exp18.common import require,sha256,digest

HIST={42:'B02',142:'R01'}
NEW={42:'A01',142:'A02'}
EXPECTED={42:43.88897008047971,142:42.176029590925346}
OUT=Path('results/pcss_phase8').absolute()


def read(path):
    return json.loads(path.read_bytes())


def summarize(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['role']=='MASTER']
    n=max(int(r['epoch']) for r in rows)
    require(n in (50,200),'horizon')
    lookup={(int(r['epoch']),r['domain'],r['label']):float(r['ap50_95']) for r in rows}
    require(len(rows)==len(lookup)==n//5*18 and all(0<=x<=1 for x in lookup.values()),'AP units')
    epochs=list(range(5,n+1,5))
    fitness={e:lookup[e,'box','macro7']+lookup[e,'mask','macro7'] for e in epochs}
    best=max(epochs,key=lambda e:(fitness[e],e))
    require({int(r['epoch']) for r in rows if r['best']=='True'}=={best} and
            {int(r['epoch']) for r in rows if r['last']=='True'}=={n},'joint fitness')
    y={e:lookup[e,'mask','macro7'] for e in epochs}
    return dict(best_epoch=best,best=y[best],last=y[n],tail=mean(y[e] for e in epochs[-6:]),
                no_tip=lookup[best,'mask','macro6_without_tip'],trace=y,pin=sha256(path))


def paired(a,b):
    require(a['trace'].keys()==b['trace'].keys(),'matched schedule')
    stamps={a['best_epoch'],b['best_epoch'],max(a['trace'])}
    if max(a['trace'])==200:
        stamps.update((100,150,200))
    return dict(**{k:100*(a[k]-b[k]) for k in ('best','last','tail','no_tip')},
                common_epoch_pp={str(e):100*(a['trace'][e]-b['trace'][e]) for e in sorted(stamps)})


def rule(rows):
    require(set(rows)=={42,142},'both seeds')
    avg={k:mean(x[k] for x in rows.values()) for k in ('best','last','tail','no_tip')}
    keep=all(x['best']>0 for x in rows.values()) and avg['best']>=.5 and avg['tail']>0 and avg['no_tip']>=0
    return dict(selected='DINO' if keep else 'COCO',mean_pp=avg,paired_pp=rows)


def historical(private):
    original={s:summarize(private/'evaluation'/t/'aps.csv') for s,t in HIST.items()}
    require(all(abs(original[s]['best']-v/100)<1e-14 for s,v in EXPECTED.items()) and
            abs(mean(x['best'] for x in original.values())-43.03249983570253/100)<1e-14,'unit regression')
    return original


def freeze():
    from .mirror import mirror
    from .evaluate import save
    private=Path(os.environ['P8_ARCH'])
    jobs=mirror()['rows']
    require(not any(r['job'].startswith(('A03_','A04_','B0','C0')) and
                    not r['job'].startswith(('A03_fcheck_','A04_fcheck_')) for r in jobs),'selection too late')
    original=historical(private)
    state=read(OUT/'g0/H2.json')
    require(state['status']=='PASS_CPU_STATE_READBACK','H2')
    delta,proof={},{}
    for s,t in NEW.items():
        p=HIST[s]
        g2=read(OUT/'replay'/f'seed{s}.json')
        require(read(OUT/'evaluation'/(p+'.json'))['status']=='PASS_H4_AP' and
                state['tasks'][p]['count']==41 and {0,5,50,100,185,190,195,200}<=set(state['tasks'][p]['retained']),
                'H2/H4/state support')
        refs={}
        for stage in ('pair','early','l1','smoke','formal'):
            valid=(t+'_'+stage+'_',t+'_resume_') if stage=='formal' else (t+'_'+stage+'_',)
            record,=[r for r in jobs if r['job'].startswith(valid) and r['status']=='PASS']
            path=private/'ledger'/record['job']
            require(read(path/'CLAIM.json')['dependencies']['cpu']==g2['receipt'],'replay pin')
            refs[stage]=record['receipt']
        a=read(OUT/t/'formal/ARCHIVE.json')
        ev=read(OUT/t/'formal/REPLAY.json')
        candidate=summarize(private/'formal'/t/'evaluation/aps.csv')
        require(a['states']==41 and a['best']['MASTER']==candidate['best_epoch'] and
                ev['aps']==candidate['pin'] and ev['archive']==a['sha256'] and ev['status']=='PASS_G8',
                'A state or AP')
        delta[s]=paired(original[s],candidate)
        proof[s]=dict(stages=refs,historical=original[s]['pin'],new=candidate['pin'],
                      dino_best=original[s]['best_epoch'],coco_best=candidate['best_epoch'])
    decision=dict(**rule(delta),comparison='P7-DINO minus P8-COCO',units='pp',proof=proof)
    path=OUT/'INITIALIZATION_DECISION.json'
    save(path,json.loads(json.dumps(decision)))
    print(decision['selected'],decision['mean_pp'],sha256(path))


if __name__=='__main__':
    freeze()
