"""Reproducible paired cases after full study closure. Only counts go to Git."""
import json
from .policy import PY,private,read,sha256,require,seal
from .endpoint_replay import CompletedStudy,SEEDS,PUBLIC,common,csv_once,design,fixed,replay,selection

# Treat the two seeds symmetrically. Always show both directions and all category counts.
COMPARISONS={'K3':('S0','S1'),'K4':('J0','P0'),'K7':('A0','SP'),'K9':('J0','SP')}
KINDS=('repeated_gain','repeated_loss','single_gain','single_loss','opposite','both_hit','both_miss','same_mixed')


def category(base,proposed):
    a,b=[int(r)-int(l) for l,r in zip(base,proposed,strict=True)]
    if a*b<0:
        return 'opposite'
    if a or b:
        return ('repeated_' if a==b else 'single_')+('gain' if a+b>0 else 'loss')
    return 'both_hit' if all(base) else 'both_miss' if not any(base) else 'same_mixed'


def paired_cases(study):
    pick=selection(study)
    table=design()[0]
    gt,_,sizes,keys=table
    orders={}
    flags={}
    from collections import Counter
    for m in sorted({arm for pair in COMPARISONS.values() for arm in pair}):
        for s in SEEDS:
            e=int(pick[m,s,'best']['epochs'])
            votes=[]
            for mode in ('FIXED','STANDARD'):
                ev=study.evaluation(m,s,e,mode=mode)
                records,_=replay(ev,table)
                orders[m,s]={im:j for j,im in enumerate(records)}
                votes.append(fixed(records,table,ev.summary)[0])
            flags[m,s]=votes
    summary=[]
    gallery={}
    for name,(before,after) in COMPARISONS.items():
        counts=Counter()
        eligible=Counter()
        for i,(im,ord_) in enumerate(keys):
            base=[int(flags[before,s][0][i]) for s in SEEDS]
            proposed=[int(flags[after,s][0][i]) for s in SEEDS]
            k=category(base,proposed)
            counts[k]+=1
            if any(flags[m,s][0][i]!=flags[m,s][1][i] for m in (before,after) for s in SEEDS):
                continue
            eligible[k]+=1
            if k not in ('repeated_gain','repeated_loss','single_gain','single_loss','opposite'):
                continue
            # keys are lexicographically sorted by image stem hash and GT ordinal.
            case=dict(image=im,ordinal=ord_,label=common.LABELS[gt[im][ord_]],scale=sizes[im,ord_],kind=k,
                      methods=[dict(method=m,seed=s,hit=int(flags[m,s][0][i]),image_index=orders[m,s][im],
                                    epoch=int(pick[m,s,'best']['epochs'])) for s in SEEDS for m in (before,after)])
            gallery.setdefault((name,k),case)
        require(sum(counts.values())==296,'case accounting')
        for k in KINDS:
            summary.append(dict(key=name,baseline=before,method=after,pattern=k,instances=counts[k],
                               standard_agreement=eligible[k]))
    out={}
    for k in COMPARISONS:
        for label,labels in [('gain',('repeated_gain','single_gain')),('loss',('repeated_loss','single_loss')),
                             ('opposite',('opposite',))]:
            row=next((gallery[k,l] for l in labels if (k,l) in gallery),None)
            if row is not None:
                out[k+'_'+label]=row
    return out,summary


READ=r"""
from scripts.pcss_phase9.policy import *
from scripts.pcss_phase9.state import profile
from tools.pcss_phase2.run import approved_val
from pathlib import Path
import hashlib,json
v,_=approved_val(profile(42))
val=v['val_metadata']
cfg=Path(val['val_config_path'])
index=Path(val['val_metadata_path'])
require(sha256(cfg)==val['val_config_sha256'] and sha256(index)==val['val_files_sha256'] and
        read(cfg)==val['val_config'],'frozen VAL manifest')
root=Path(val['val_config']['path']).resolve(strict=True)
data=read(index)['entries']
require(len(data)==154 and not any(k.lower() in ('test','testing') for k in root.parts),'VAL scope')
members={}
for row in data:
    item=row['image']
    rel=Path(item['path'])
    require(len(rel.parts)==3 and rel.parts[:2]==('images','val') and rel.name not in ('.','..'),'VAL path')
    key=hashlib.sha256(rel.stem.encode('utf8')).hexdigest()
    if key not in requested:
        continue
    p=root/rel
    require(p.resolve(strict=True)==p and p.is_file() and sha256(p)==item['sha256'] and
            p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff') and key not in members,'VAL source')
    members[key]=[str(rel),item['sha256'],p.stat().st_size]
require(sorted(members)==requested,'missing requested VAL examples')
print(json.dumps(dict(root=str(root),files=members,manifest=sha256(index))))
"""


def photographs(study,cases):
    import shlex
    from .link import remote
    from .coordinator import retry,root_for,env
    from .resources import windows_space
    from .archive import receive,read_index
    root=private()/'cases'
    request=sorted({v['image'] for v in cases.values()})
    require(0<len(request)<=12,'case roster')
    receipt=root/'SOURCE.json'
    if not receipt.exists():
        job=study.receipts['formal_SP_142_200']['id']
        commit=read(private()/'ledger/dispatch'/(job+'.json'))['commit']
        command=env(root_for(commit))+f'{PY} -B -'
        result=json.loads(retry(lambda:remote(command,(f'requested={request!r}\n'+READ).encode())))
        seal(receipt,result)
    source=read(receipt)
    require(sorted(source['files'])==request,'VAL case identity')
    index={rel:[pin,n] for rel,pin,n in source['files'].values()}
    require(len(index)==len(request),'duplicate path')
    dst=root/'originals'
    if not all((dst/r).exists() for r in index):
        windows_space(private(),sum(v[1] for v in index.values()))
        receive(shlex.quote(source['root']),dst,index)
    return seal(root/'PHOTOS.json',dict(source=sha256(receipt),readback=read_index(dst,index),study=study.pin))


def run():
    study=CompletedStudy()
    cases,summary=paired_cases(study)
    local=seal(private()/'cases/INSTANCES.json',dict(study=study.pin,cases=cases))
    photos=photographs(study,cases)
    return seal(PUBLIC/'CASES.json',dict(unblind=study.pin,instances=local,originals=photos,
           table=csv_once(PUBLIC/'case_counts.csv',summary),examples=len(cases),comparisons={k:list(v) for k,v in COMPARISONS.items()},
           rule='MASTER Best. Four decisions agree with postfiltered Standard. Prefer repeat then first SHA/ordinal.'))


if __name__=='__main__':
    print(run())
