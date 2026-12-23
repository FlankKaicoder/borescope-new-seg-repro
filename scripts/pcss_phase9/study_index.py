"""Private Windows archive access for the final analysis. Only called after the whole queue closes."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean
import csv
import io
import math
from .policy import ARMS, MATRIX, PLAN, OPS_PIN, OUT, PIN, private, read, require, seal, sha256, digest
from .integrity import segment
from .queue import graph
from .evaluate import EVALUATOR

EPOCHS=tuple(range(5,201,5))
SEEDS=(42,142)
METHODS=('legacy',*MATRIX['arms'].keys())
EFFECTS=(
    (('J0',1),('legacy',-1)), (('S0',1),('J0',-1)), (('S1',1),('J0',-1)),
    (('S1',1),('S0',-1)), (('P0',1),('J0',-1)), (('A0',1),('S1',-1)),
    (('SP',1),('S1',-1)), (('SP',1),('A0',-1)), (('SP',1),('P0',-1)),
    (('SP',1),('J0',-1)), (('SP',1),('S1',-1),('P0',-1),('J0',1)))
CONTRASTS={'K'+str(k):v for k,v in enumerate(EFFECTS)}
require([''.join(('+' if s==1 and i else '-' if s==-1 else '')+m for i,(m,s) in enumerate(row))
         for row in EFFECTS]==MATRIX['contrasts'],'contrast sign or order')
HISTORY=OUT.parent/'pcss_phase4/seed142_h200_20261208/comparison'
LEGACY_PIN='eaf57cae9090aa1f55ff35dde52e48e06dcd10c7a2f06aba747526282e881a7d'
PUBLIC=OUT/'evaluation'


def csv_once(path,rows):
    rows=list(rows)
    require(rows and all(r.keys()==rows[0].keys() for r in rows),'CSV schema')
    h=io.StringIO()
    writer=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data=h.getvalue().encode('utf-8-sig')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb') as f:
            f.write(data)
    require(path.read_bytes()==data,'immutable table drift '+path.name)
    return sha256(path)


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def joint_best(trace):
    """Both metrics come from one unrounded checkpoint. Later epoch wins an exact tie."""
    require(sorted(trace)==list(EPOCHS) and
            all(len(row)==2 and all(math.isfinite(x) and 0<=x<=1 for x in row) for row in trace.values()),
            'incomplete Standard epoch sequence')
    return max(trace,key=lambda e:(trace[e][0]+trace[e][1],e))


def paired_effects(two_seed):
    """Supports scalars and arrays, including within-seed paired group draws."""
    require(set(two_seed)=={(m,s) for m in METHODS for s in SEEDS},'two-seed roster')
    return {(k,s):sum(sign*two_seed[m,s] for m,sign in terms)
            for k,terms in CONTRASTS.items() for s in SEEDS}


def grade(k,effect_pp,last_pp,tail_pp,macro6_pp):
    require(k in CONTRASTS and len(effect_pp)==2 and
            all(math.isfinite(v) for v in (*effect_pp,last_pp,tail_pp,macro6_pp)),'paired grade')
    if k=='K10':
        return 'interaction'
    avg=mean(effect_pp)
    strong=min(effect_pp)>0 and avg>=.50
    if k=='K0':
        if strong and tail_pp>0 and min(last_pp,macro6_pp)>=0:
            return 'A'
        return 'B' if avg>0 else 'C'
    return '较强重复正向信号' if strong else ('有限正向信号' if avg>0 else '未获得主指标支持')


def candidates(values_pp):
    require(set(values_pp)==set(MATRIX['arms']) and all(math.isfinite(x) for x in values_pp.values()),
            'eligible YOLO11-Opt methods')
    peak=max(values_pp.values())
    return tuple(m for m in MATRIX['arms'] if peak-values_pp[m]<.50)


@dataclass(frozen=True)
class Evaluation:
    method: str
    seed: int
    epoch: int
    role: str
    mode: str
    summary: dict
    prediction: Path
    receipt: str
    state: str


class CompletedStudy:
    def __init__(self):
        base=private()
        p=base/'ledger/UNBLIND.json'
        require(p.is_file(),'all 130 nodes must close before research analysis')
        permission=read(p)
        require(permission['protocol']==PIN and permission['operations']==OPS_PIN and
                set(permission['arms'])==set(ARMS),'signed study identity')
        self.pin=sha256(p)
        self.receipts={k:read(base/'accepted'/(k+'.json')) for k in graph()['order']}
        require(len(self.receipts)==130 and digest(self.receipts)==permission['receipts'] and
                all(x['protocol']==PIN and x['node']==k for k,x in self.receipts.items()),'receipt set')
        self.arms={}
        for task,pin in permission['arms'].items():
            fp=base/'arms'/(task+'.json')
            require(pin==sha256(fp)==self.receipts['formal_'+task+'_200']['arm_index'],'arm signature')
            v=read(fp)
            require(v['task']==task and v['engineering']['update']==4200 and len(v['predictions'])==160
                    and len(v['states'])==41,'incomplete arm')
            self.arms[task]=v
        usage=permission['used']
        require([usage[k] for k in ('formal','val','history_val','diagnostics')]==[50400,1920,3,110],
                'incomplete scientific count')
        path=HISTORY/'val_overall_by_epoch.csv'
        require(sha256(path)==LEGACY_PIN,'historical trace')
        self.history={(int(r['seed']),int(r['epoch']),r['role'],r['mode']):r
                      for r in read_csv(path) if r['arm']=='j0'}
        require(len(self.history)==320,'full historical J0 trace')

    @lru_cache(maxsize=130)
    def closed(self,node):
        ack=self.receipts[node]
        path=segment(ack)
        require(read(path.parent/'CLOSE.json')['ok'],'failed source')
        return path/'run',read(path.parent/'MANIFEST.json')

    def file(self,node,name):
        root,table=self.closed(node)
        p=root/name
        require('run/'+name in table and p.resolve(strict=True)==p and sha256(p)==table['run/'+name][0],
                'changed private member')
        return p

    def evaluation(self,m,s,e,role='MASTER',mode='STANDARD'):
        require(m in METHODS and s in SEEDS and e in EPOCHS and role in PLAN['val']['roles']
                and mode in PLAN['val']['modes'],'out-of-protocol endpoint')
        tag=f'{e:03}_{role}_{mode}'
        if m=='legacy':
            require([s,e] in PLAN['historic_val'] and role=='MASTER' and mode=='STANDARD','historical scope')
            node=f'history_{s}_{e}'
        else:
            node=f'formal_{m}_{s}_{((e+24)//25)*25:03}'
        receipt=self.file(node,'val/'+tag+'.json')
        raw=read(receipt)
        data=raw['evaluation']
        path=self.file(node,'val/'+tag+'.npz')
        pin=raw['predictions']['sha']
        check=raw['checkpoint']
        require(raw['binding']['method']==f"{'J0' if m=='legacy' else m}_{s}" and raw['epoch']==e
                and raw['role']==role and raw['mode']==mode and raw['evaluator']==EVALUATOR
                and pin==sha256(path) and raw['evaluation_sha256']==digest(data) and
                data['images']==154 and data['instances']==296,'evaluation binding')
        if m=='legacy':
            hist=self.history[s,e,role,mode]
            require(hist['checkpoint_sha256']==check and
                    all(float(hist['native_'+d+'_ap50_95'])==data[d+'_map'] for d in ('mask','box')),
                    'historical evaluation correspondence')
        else:
            arm=self.arms[f'{m}_{s}']
            require(check==arm['states'][str(e)] and pin==arm['predictions'][tag],'snapshot selection')
        return Evaluation(m,s,e,role,mode,data,path,sha256(receipt),check)
