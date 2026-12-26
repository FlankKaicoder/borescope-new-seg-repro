"""Offline check of the public Phase 9 release. Python standard library only."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import csv
import json
import math
import re

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE/'results/pcss_phase9'
DATA=ROOT/'evaluation'
ARM=('legacy','J0','S0','S1','P0','A0','SP')
ROLE=('MASTER','EMA')
SEED=('42','142')
SCORE='mask_ap50_95'


def check(flag,what):
    if not flag:
        raise ValueError(what)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def body(path):
    return json.loads(path.read_bytes())


def rows(base):
    with (DATA/(base+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def inputs():
    eng=ROOT/'engineering'
    final=body(eng/'FINAL_AUDIT.json')
    release=body(eng/'FINAL_POWER.json')
    check(len(release['conditions'])==9 and all(v is True for v in release['conditions'].values()) and
          final['study']==release['study'] and len(final['arms'])==12 and
          final['effective']==dict(formal=50400,diagnostics=110,val=1920,history_val=3),'study')
    for k,v in release['inputs'].items():
        check(pin(eng/(k+'.json'))==v,k)
    for k,v in final['arms'].items():
        check(pin(eng/(k+'_H200.json'))==v,k)
    inventory={}
    for name,v in release['books'].items():
        f=DATA/(name+'.json')
        obj=body(f)
        check(pin(f)==v and obj['unblind']==final['study'],name)
        for k,h in obj.get('files',{}).items():
            inventory[('training/' if name=='TRAINING' else '')+k]=h
    panel=body(DATA/'PANELS.json')
    check(panel['cases']==pin(DATA/'CASES.json') and panel['unblind']==final['study'],'case labels')
    inventory.update(native=body(DATA/'NATIVE.json')['endpoints'],panels=panel['table'],
                     case_counts=body(DATA/'CASES.json')['table'])
    check(len(inventory)==34 and {DATA/(k+'.csv') for k in inventory}==set(DATA.rglob('*.csv')),'CSV roster')
    for k,h in inventory.items():
        check(pin(DATA/(k+'.csv'))==h,k)
    return len(inventory)


def eq(a,b):
    check(math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-12),(a,b))


def endpoints():
    data=rows('epochs')
    epochs={(r['method'],r['seed'],r['role'],r['mode'],int(r['epoch'])):r for r in data}
    check(len(epochs)==len(data)==2240,'epoch rows')
    values=rows('endpoints')
    ends={(r['method'],r['seed'],r['role'],r['span']):r for r in values}
    check(len(ends)==len(values)==84,'endpoint rows')
    points=('gt','detections','box_tp','box_fp','box_fn','mask_tp','mask_fp','mask_fn')
    for m in ARM:
        for s in SEED:
            for role in ROLE:
                seq=range(5,201,5)
                standard={e:epochs[m,s,role,'STANDARD',e] for e in seq}
                fixed={e:epochs[m,s,role,'FIXED',e] for e in seq}
                for e in seq:
                    check(standard[e]['checkpoint']==fixed[e]['checkpoint'],'checkpoint identity')
                best=max(seq,key=lambda e:(float(standard[e]['box_ap50_95'])+float(standard[e][SCORE]),e))
                for span,picks in [('best',[best]),('last',[200]),('tail6',list(seq)[-6:])]:
                    r=ends[m,s,role,span]
                    check(r['epochs']=='|'.join(map(str,picks)) and int(r['points'])==len(picks),'selection')
                    for k in list(r)[6:]:
                        source=fixed if k in points or k.startswith('fixed_') else standard
                        raw=[source[e][k] for e in picks]
                        if all(v!='' for v in raw):
                            eq(r[k],mean(map(float,raw)))
                        else:
                            check(r[k]=='','undefined value')
    for r in rows('means'):
        for k in list(r)[3:]:
            vals=[ends[r['method'],s,r['role'],r['span']][k] for s in SEED]
            if all(v!='' for v in vals):
                eq(r[k],mean(map(float,vals)))
            else:
                check(r[k]=='','undefined mean')
    return ends


def effects(ends):
    terms=body(BASE/'configs/pcss_phase9/matrix.json')['contrasts']
    records=rows('tiers')
    check(len(terms)==11 and len(records)==22,'comparisons')
    for row in records:
        formula=terms[int(row['key'][1:])]
        check(row['contrast']==formula,'contrast')
        pairs=re.findall(r'([+-]?)([a-zA-Z0-9]+)',formula)
        def delta(s,span,score=SCORE):
            v=sum((-1 if op=='-' else 1)*float(ends[m,s,row['role'],span][score]) for op,m in pairs)
            return v if score in ('mask_tp','mask_fp','mask_fn') else v*100
        for s in SEED:
            eq(row['seed'+s+'_pp'],delta(s,'best'))
        for span in ('best','tail6','last'):
            eq(row[span+'_pp'],mean(delta(s,span) for s in SEED))
        eq(row['macro6_pp'],mean(delta(s,'best','macro6_'+SCORE) for s in SEED))
        for short in ('tp','fp','fn'):
            eq(row[short+'_change'],mean(delta(s,'best','mask_'+short) for s in SEED))
    avg={m:100*mean(float(ends[m,s,'MASTER','best'][SCORE]) for s in SEED) for m in ARM[1:]}
    check([m for m,v in avg.items() if max(avg.values())-v<.5]==body(DATA/'METRICS.json')['candidates'],'candidates')
    return avg


def verify():
    count=inputs()
    ends=endpoints()
    scores=effects(ends)
    native=rows('native')
    check(len(native)==48 and len({r['native_sha256'] for r in native})==44
          and {r['native'] for r in native}=={'2843973'} and len({r['topology'] for r in native})==1,'exports')
    instances=rows('panels')
    check(len(instances)==48 and len({r['panel'] for r in instances})==12,'gallery')
    for r in native+instances:
        check(r['epoch']==ends[r['method'],r['seed'],r.get('role','MASTER'),r.get('span','best')]['epochs'],
              'wrong checkpoint')
    print(count,'CSV files. Checked 2240 evaluation rows, 84 endpoints and 22 paired comparisons.')
    print('MASTER Best Mask AP50-95 (%)', {m:round(v,4) for m,v in scores.items()})


if __name__=='__main__':
    verify()
