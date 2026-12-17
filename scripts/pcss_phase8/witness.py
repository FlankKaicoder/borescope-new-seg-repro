"""Windows-side cross-path gates from independent formal journals and immutable job receipts."""
import os
import json
from pathlib import Path
from tools.exp18.common import sha256,require,digest
from .decision import OUT,read,NEW
from .evaluate import save
from .mirror import mirror

BASE=Path(os.environ['P8_ARCH'])


def source(t,stage):
    doc=read(OUT/t/stage/'ARCHIVE.json')
    f=BASE/'packages'/doc['job']
    require(read(f/'VERIFIED.json')==doc and sha256(f/'MANIFEST.json')==doc['inventory'],'archive')
    return f/'restored/j0'


def verify(ledger,t,mode):
    rows=[v for v in ledger['rows'] if v['job'].startswith(t+'_'+mode+'_') and v['status']=='PASS']
    record,=rows
    d=BASE/'ledger'/record['job']
    claim=read(d/'CLAIM.json')
    require(claim['dependencies']['decision']==sha256(OUT/'INITIALIZATION_DECISION.json'),'initialization pin')
    result=read(d/'RESULT.json')['summary']
    require(result['updates']==record['spent']['equivalence_steps'] and result['eval']==0,'engineering charge')
    return dict(result,job=d.name,receipt=record['receipt'])


def main():
    book=mirror()
    require(read(OUT/'INITIALIZATION_DECISION.json')['selected']=='COCO','selected J0')
    doc={}
    for seed,t in NEW.items():
        formal=source(t,'formal')
        raw=formal/'steps.jsonl'
        require(sha256(raw)==read(OUT/t/'formal/JOURNAL.json')['logs'],'journal')
        rows=[json.loads(s) for s in raw.read_bytes().splitlines()]
        ignore={'peak_reserved_bytes','peak_allocated_bytes','seconds'}
        steps=[digest({k:v for k,v in r.items() if k not in ignore}) for r in rows]
        resume=read(source(t,'smoke')/'RESUME.json')
        require(resume['continuous']==resume['reloaded'],'smoke preview')
        j0=digest(resume['continuous']['state'])
        stages={m:verify(book,t,m) for m in ('late','off','zero')}
        late=stages['late']['segments']
        require(len(late)==2 and late[0]['start']==185 and late[0]['stop']==3991,'transition')
        for mode,value in stages.items():
            seg=value['segments']
            for r in seg:
                i,j=r['start']*21,r['stop']
                require(j-i==r['steps']<=106 and r['digest']==digest(steps[i:j]),'formal non-resource fields')
            require(seg[-1]['start']==200 and '200' in seg[-1]['matches'],'E200')
            if mode!='late':
                a,b,c,d,e=seg
                require(a['preview']==b['preview']==j0 and a['matches']['5']==b['matches']['5']
                        and c['matches']['185']==late[0]['matches']['185']
                        and d['matches']['190']==late[0]['matches']['190']
                        and d['preview']==late[0]['preview'] and e['matches']==late[1]['matches'],
                        'path state U106, U3991 or E200')
        require(stages['off']['segments']==stages['zero']['segments'],'off and zero')
        doc[t]=stages
        print('MATCHED',t,seed,'U106 U3991 E200')
    save(OUT/'g0/G3_S.json',dict(status='PASS_G3_S',decision=sha256(OUT/'INITIALIZATION_DECISION.json'),
        arms=doc,charges=book['charged'],reserved=book['reserved']))


if __name__=='__main__':
    main()
