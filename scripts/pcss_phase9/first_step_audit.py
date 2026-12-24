"""Numerical failure audit with archived TRAIN tensors only. No model or optimizer construction."""
import math
from collections import defaultdict
import numpy as np
from .policy import OUT, PIN, CAL, private, require, read, seal, sha256
from .calibration import ROUTES
from .engineering_evidence import ticket, data_lines
from .integrity import segment
from .measurement import fetch_cache
from .gradient_hold import suspension


def independent_norms(layer_map):
    pieces=defaultdict(list)
    for name,tensor in layer_map.items():
        require(not tensor.requires_grad and tensor.device.type=='cpu','archived component')
        if name.startswith('pcss_decoder.'):
            groups=['decoder']
        elif name.startswith('region_projection.'):
            groups=['projection']
        else:
            require(name.startswith('model.'),'unknown parameter')
            i=int(name.split('.')[1])
            groups=['native']
            if i<11:
                groups.append('backbone')
            elif i<=16:
                groups.append('neck')
                if i==16:
                    groups.append('p3')
            else:
                groups.append('proto' if name.startswith('model.23.proto.cv2.') else 'other')
        x=tensor.numpy().astype(np.float64,copy=False)
        parts=float(np.sum(np.square(x),dtype=np.float64))
        for d in groups:
            pieces[d].append(parts)
    return {k:math.sqrt(math.fsum(v)) for k,v in pieces.items()}


def run():
    ref=ticket('calibrate')
    r=segment(ref)/'run'
    decision=read(r/'LAMBDA.json')
    require(ref['decision']==sha256(r/'LAMBDA.json') and decision['cache_manifest']==sha256(r/'CACHE.json') and
            decision['protocol']==PIN and decision['trial']==0 and
            decision['evidence']==sha256(r/'VIRTUAL_0.json'),'bound G5')
    state,=[x for x in read(r/'VIRTUAL_0.json')['records'] if x['seed']==142 and x['u']==1]
    key='g_142_000_0001'
    cache=read(r/'CACHE.json')[key]
    vectors=fetch_cache(private()/'gradients'/ref['id']/'restored'/(key+'.pt'),cache)
    require(set(vectors)=={'Y','S0','S1','A','AN'},'component coverage')
    norms={k:independent_norms(z) for k,z in vectors.items()}
    rows=[]
    for m in ['S0','S1','P0','A0','SP']:
        node=f'smoke_{m}_142'
        held=private()/'ledger/holds'/(node+'.json')
        if held.exists():
            work=private()/'segments'/suspension(held)/'restored'
            problem=read(held)
            failed=problem['attempted']==1
        else:
            work=segment(ticket(node))
            failed=False
        claim=read(work/'CLAIM.json')
        require(claim['weights']==decision['weights'] and claim['math']==decision['math'] and
                claim['task']==m+'_142','Smoke identity')
        if failed:
            proof=problem['guard']
        else:
            log=data_lines(work/'run/steps.jsonl')[0]
            require(log['step']==1 and log['observation'],'missing U1')
            proof=log['observation']['reconstruction']
        w={'Y':1.}
        for mode in ROUTES[m]:
            w[mode]=decision['weights'][0 if mode.startswith('S') else 1]
        require(set(proof['limit'])=={d for component in w for d in norms[component]},'domain map')
        for d,bound in sorted(proof['limit'].items()):
            strength=sum(abs(v)*norms[k].get(d,0.) for k,v in w.items())
            independent=CAL['reconstruction'][0]+CAL['reconstruction'][1]*strength
            require(math.isclose(independent,bound,abs_tol=1e-12,rel_tol=1e-12),'U1 limit drift '+m+' '+d)
            rows.append(dict(method=m,domain=d,recorded_limit=bound,independent_limit=independent,
                             recorded_error=proof['error'][d],relative_percent=100*proof['error'][d]/strength,
                             failed=proof['error'][d]>bound))
    return seal(OUT/'engineering/SEED142_U1.json',dict(protocol=PIN,decision=ref['decision'],
        archived=cache['sha'],gradient_names=list(sorted(vectors)),rows=rows,
        g5_unit_reconstruction=state['reconstruction'],new_forward=0,new_vjp=0,new_adamw=0))


if __name__=='__main__':
    print(run())
