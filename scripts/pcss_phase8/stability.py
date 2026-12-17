"""Independent CPU audit of paired full-stream exposure, optimizer and gradient evidence."""
import json
import math
from statistics import median
import sys

from tools.exp18.common import require,digest,sha256
from .paired import BASE,OUT,read,csv_write
from .evaluate import save
from .policy import ARMS,RULES,arm_id

KEYS=('native_batch_sha256','trace_sha256','sources','p8','images','epoch','step','criterion',
      'loss_weights','lr','weight_decay','betas','projection_active','projection_updates')


def lines(path):
    with path.open('rb') as f:
        for line in f:
            yield json.loads(line)


def single(t):
    q=ARMS[t]
    require(arm_id(t)=='j1','auxiliary arm')
    seed=q['seed']
    path=OUT/t/'formal'
    archive=read(path/'ARCHIVE.json')
    folder=BASE/'packages'/archive['job']/'restored/j1'
    native=OUT/('A01' if seed==42 else 'A02')/'formal/JOURNAL.json'
    proof=read(path/'JOURNAL.json')
    require(proof['logs']==sha256(folder/'steps.jsonl') and
            proof['input_hash']==read(native)['input_hash'] and proof['initial']==read(native)['initial'],
            'J0 anchor')
    replay=BASE/'replay'/('replay42_02' if seed==42 else 'replay142_01')/'BATCHES.jsonl'
    require(sha256(replay)==read(OUT/'replay'/f'seed{seed}.json')['ledger'],'frozen supervision')
    bound=read(OUT/'calibration/G3_C.json')['summary']['coefficient']
    base=read(folder/'START.json')
    rows=[]
    keys=[]
    scales=[]
    clipped=0
    losses=[]
    totals={k:0 for k in ('instances','valid','anchors','positives','relations','repeats')}
    active=[0]*7
    mx=0
    for u,(r,x) in enumerate(zip(lines(folder/'steps.jsonl'),lines(replay),strict=True),1):
        a=r['p8']
        w=bound*min(1.,u/105)
        require(x['step']==r['step']==u and x['source']==r['trace_sha256'] and
                x['native']==r['native_batch_sha256'] and a=={k:x[k] for k in
                    ('identity','trace','active_class','peak_image',*totals)},'identity and geometry')
        require(r['geometry']==q['aux'] and r['projection_active'] and a['anchors']>0 and
                r['projection_updates']==r['ema_updates']==u and not r['amp_skips'] and
                r['loss_weights']==dict(yolo=1.,supcon=w,pcss=0.) and math.isclose(
                r['yolo_loss']+w*r['supcon_loss'],r['loss'],rel_tol=1e-6,abs_tol=1e-5),'objective')
        require(0<r['postclip']['joint']<=10.001 and math.isfinite(r['preclip']['joint']) and
                math.isfinite(r['loss']) and r['amp_scale']>0,'finite gradients')
        for k in totals:
            totals[k]+=a[k]
        active=[x+y for x,y in zip(active,a['active_class'],strict=True)]
        mx=max(mx,r['preclip']['joint'])
        clipped+=int(r['preclip']['joint']>10)
        losses.append(r['supcon_loss'])
        if not scales or scales[-1][1]!=r['amp_scale']:
            scales.append([u,r['amp_scale']])
        keys.append(digest({k:r[k] for k in KEYS}))
        if u in RULES['observe']:
            obs=folder/f'gradient_{u:04}.json'
            d=read(obs)
            require(d['mode']==q['aux'] and d['step']==u and d['identity']==a['identity'] and
                    d['loss']==r['supcon_loss'] and w==d['coefficient'] and d['proto']['supcon_tensors']==0
                    and set(d['vjp'])=={'conv_fp32','recast'} and all(v['finite'] for v in d['vjp'].values()),
                    'isolated VJP receipt')
            row=dict(arm=t,seed=seed,step=u,coefficient=w,scale=r['amp_scale'],anchors=a['anchors'],
                     supcon=d['loss'],preclip=r['preclip']['joint'],postclip=r['postclip']['joint'],
                     proto_native=d['proto']['native_norm'],receipt=sha256(obs))
            for name in ('backbone','p3'):
                g=d['domains'][name]
                require(all(math.isfinite(z) for z in g.values()) and
                        g['native_tensors']==g['supcon_tensors']>0 and
                        g['native_density']>0 and g['supcon_density']>0 and
                        math.isclose(g['scaled_ratio'],w*g['supcon_norm']/g['native_norm'],rel_tol=1e-12),
                        'gradient domain')
                row.update({name+'_'+k:z for k,z in g.items()})
            rows.append(row)
    require(len(keys)==4200 and len(rows)==11 and sum(active)==totals['anchors'],'observation count')
    csv_write(path/'OBSERVATIONS.csv',rows)
    summary=dict(arm=t,seed=seed,initial=proof['initial'],projection=base['initial_projection_sha256'],
                 supply=digest(keys),steps=len(keys),active_class=active,totals=totals,scales=scales,
                 clipped=clipped,peak_preclip=mx,median_supcon=median(losses),observations=len(rows),
                 domains={})
    for name in ('backbone','p3'):
        ratios=[r[name+'_scaled_ratio'] for r in rows]
        summary['domains'][name]=dict(median_ratio=median(ratios),maximum=max(ratios),
             above_075=sum(v>.75 for v in ratios),negative_cosine=sum(r[name+'_cosine']<0 for r in rows),
             min_density=min(r[name+'_supcon_density'] for r in rows))
    save(path/'STABILITY.json',summary)
    return summary


def check(t):
    s=single(t)
    if t.startswith('C'):
        b=single('B'+t[1:])
        fields=('seed','initial','projection','supply','steps','active_class','totals')
        require(all(s[k]==b[k] for k in fields) and s['projection'],'paired geometry')
        save(OUT/t/'formal/PAIR.json',dict(status='PASS',arms=[b['arm'],t],**{k:s[k] for k in fields}))
    print(t,s['steps'],s['scales'],s['domains'])


if __name__=='__main__':
    check(sys.argv[1])
