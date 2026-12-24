"""HOLD-only numerical forensics. No model, autograd, optimizer, or performance reads."""
import json
import math
import numpy as np
from .archive import read_index
from .coordinator import root_for,env
from .engineering_evidence import ticket
from .first_step_audit import independent_norms
from .integrity import segment
from .link import remote
from .measurement import fetch_cache
from .policy import (OUT, PIN, PY, CAL, read, sha256, digest, require, private, seal)

ENG=OUT/'engineering'

# Only the five TRAIN positions with confirmed failures, from the frozen replay records.
FROZEN=r"""
from scripts.pcss_phase9.policy import *
from tools.pcss_phase2.packets import reference,replay_fingerprint,pilot_packets
from tools.pcss_phase3.packets import native_fingerprint
from tools.pcss_phase4 import replay_packets as p
root,summary=p.read_marker(read(SOURCE/'configs/pcss_phase4/phase4_seed142.json')['replay_root'],REPLAY)
out={}
for seed,u in [(42,64),(42,105),(142,1),(142,106),(142,1040)]:
    e,b=divmod(u-1,21)
    if seed==42:
        rows=reference(e)
        r=rows[b]
        base=native_fingerprint(r['native'],r['traces'])
        pair=replay_fingerprint(r,pilot_packets.SOURCE_ARM)
        trace=digest([z['trace_sha256'] for z in r['traces']])
    else:
        rows=p.load_epoch(root,summary,e)
        r=rows[b]
        base=digest(p.reference_identity('j0',r))
        require(base==digest(p.reference_identity('c0',r)),'native identity')
        pair=digest(p.reference_identity('c2',r))
        trace=r['trace_sha256']
    n=r['native']
    check=[n['step'],e+1,b,n['images'],n['augmented_tensors_sha256'],trace]
    require(len(rows)==21 and n['step']==u and read(ROOT/'history'/str(seed)/'train.json')['inputs'][u-1]==check,
            'TRAIN mismatch')
    out[f'{seed}_{u}']=dict(epoch=digest(rows),native=base,spatial=pair,identity=digest(check))
print(json.dumps(out))
"""


def receipt(ack,rel,b,reference,field):
    base=segment(ack)
    table=read(base.parent/'MANIFEST.json')
    intent=base/rel
    end=intent.with_suffix('.closed')
    for f in (intent,end):
        require(sha256(f)==table[f.relative_to(base).as_posix()][0],'packet chain')
    info=read(intent)
    require(read(end)==dict(intent=sha256(intent),retired=21) and
            info['records'][b]['content_sha256']==reference[field] and
            info['consumed'][b]==reference['identity'],'archived packet input')
    return sha256(intent)


def failure_shape(guard):
    err,lim=guard['error'],guard['limit']
    require(set(err)==set(lim) and sorted(k for k in err if err[k]>lim[k])==guard['failed'],'failed domains')
    require(math.isclose(err['native']**2,math.fsum(err[k]**2 for k in ('backbone','neck','other','proto')),
                         rel_tol=1.e-12) and 0<=err['p3']<=err['neck'],'overlapping domains')
    atol,rtol=CAL['reconstruction']
    heads={k:100*rtol*err[k]/(lim[k]-atol) for k in ('projection','decoder') if k in err}
    return dict(failed=guard['failed'],head_error_percent=heads,
                native_error_squared_percent={k:100*(err[k]/err['native'])**2 for k in ('backbone','neck','proto','other')},
                p3_of_native_error_squared_percent=100*(err['p3']/err['native'])**2)


def check_inputs(inputs,hold,reference):
    records=[]
    used=set()
    for item in inputs['rows']:
        node=item['node']
        require(node in hold['holds'] and node not in used,'incident name')
        used.add(node)
        if node==hold['node']:
            key,=[d.name for d in (private()/'fault_inputs').glob(node+'_*')]
            guard=hold['incident']['guard']
            require(hold['incident']['failure']==item['failure'] and item['u']==hold['incident']['charged_observation'],
                    'formal failure')
        else:
            h=read(private()/'ledger/holds'/(node+'.json'))
            key,guard=h['id'],h['guard']
            require(h['failure']==item['failure'] and h['attempted']==item['u'],'Smoke failure')
        folder=private()/'fault_inputs'/key
        require(sha256(folder/'VERIFIED.json')==item['receipt'] and sha256(folder/'INDEX.json')==item['index']
                and sha256(private()/'segments'/key/'FAILURE.json')==item['failure'],'incident evidence')
        i=read(folder/'INDEX.json')
        require(read_index(folder/'restored',i['index'])==item['content'],'packet storage')
        path=folder/'restored'/i['directory']
        s=read(path/'spec.json')
        m=read(path/'manifest.json')
        p=s['bindings']['pilot']
        u=item['u']
        seed=p['seed']
        e,b=divmod(u-1,21)
        ref=reference[f'{seed}_{u}']
        paired=p['method'] in ('P0','A0','SP')
        role='c2' if paired else ('j0' if seed==42 else 'c0')
        require(p['lease']==key and p['protocol']==PIN and p['arm_id']==role and m['epoch']==s['epoch']==e
                and s['reference_sha256']==ref['epoch'] and m['bindings']==digest(s['bindings'])
                and m['packets'][b]['content_sha256']==ref['spatial' if paired else 'native']
                and m['packets'][b]['sha256']==sha256(path/f'batch_{b:03}.packet'),'frozen semantic evidence')
        native=ticket(f'formal_J0_{seed}_{(e//25+1)*25:03}')
        j0=receipt(native,f'run/packets_{e:03}.intent',b,ref,'native')
        cal=[]
        if e in CAL['states']:
            for phase in ['eligibility','collect']:
                cal.append(receipt(ticket('calibrate'),f'run/{phase}_{seed}_{e:03}/packets_{e:03}.intent',
                                   b,ref,'spatial'))
        records.append(dict(node=node,u=u,seed=seed,packet_role=role,native_receipt=j0,
                            g5_epoch_receipts=cal,**failure_shape(guard)))
    require(used==set(hold['holds']),'missing incidents')
    return records


def stored_sum_error(arrays):
    # One multiply and a separate add, in the actual Y, S1, AN order. All inputs detached.
    a=b=None
    for w,x in arrays:
        require(x.dtype==np.float32 and np.isfinite(x).all(),'cached FP32')
        t=np.multiply(x,np.float32(w),dtype=np.float32)
        u=x.astype(np.float64)*w
        a=t if a is None else np.add(a,t,dtype=np.float32)
        b=u if b is None else b+u
    require(a is not None and np.isfinite(a).all(),'empty or invalid sum')
    return float(np.square(a.astype(np.float64)-b).sum(dtype=np.float64))


def arithmetic(hold):
    ack=ticket('calibrate')
    root=segment(ack)/'run'
    decision=read(root/'LAMBDA.json')
    step=read(ENG/'SEED142_U1.json')
    require(step['decision']==ack['decision']==sha256(root/'LAMBDA.json') and
            sha256(root/'CACHE.json')==decision['cache_manifest'] and
            decision['weights']==hold['weights'] and decision['math']==hold['math'],'G5 decision')
    key='g_142_000_0001'
    entry=read(root/'CACHE.json')[key]
    require(entry['sha']==step['archived'],'archived U1')
    vectors=fetch_cache(private()/'gradients'/ack['id']/'restored'/(key+'.pt'),entry)
    norms={k:independent_norms(vectors[k]) for k in ('Y','S1','AN')}
    rows=[]
    for method,terms in [('P0',('Y','AN')),('A0',('Y','S1','A')),('SP',('Y','S1','AN'))]:
        if 'A' in terms:
            norms['A']=independent_norms(vectors['A'])
        weights=[1.,*([decision['weights'][0]] if 'S1' in terms else []),decision['weights'][1]]
        rec,=[r for r in step['rows'] if r['method']==method and r['domain']=='p3']
        denom=math.fsum(w*norms[k]['p3'] for k,w in zip(terms,weights,strict=True))
        require(math.isclose(rec['recorded_limit'],1e-7+.01*denom,rel_tol=1e-12) and rec['failed'],'scale')
        names={name for k in terms for name in vectors[k] if name.startswith('model.16.')}
        residues=[]
        for n in sorted(names):
            seq=[(w,vectors[k][n].numpy()) for k,w in zip(terms,weights,strict=True) if n in vectors[k]]
            residues.append(stored_sum_error(seq))
        diff=math.sqrt(math.fsum(residues))
        rows.append(dict(method=method,members=len(names),fp32_vs_fp64_l2=diff,denominator=denom,
                         fp32_vs_fp64_percent=100*diff/denom,smoke_recorded_percent=rec['relative_percent']))
    unit=step['g5_unit_reconstruction']
    scale=sum(norms[k]['p3'] for k in ('Y','S1','AN'))
    require(math.isclose(unit['limit']['p3'],1e-7+.01*scale,rel_tol=1e-12),'unit witness')
    return dict(seed=142,u=1,domain='p3',cache=entry['sha'],rows=rows,
                g5_unit_coefficient_witness_percent=100*unit['error']['p3']/scale)


def run():
    hold=read(ENG/'HOLD_U1040.json')
    inputs=read(ENG/'FAULT_INPUTS.json')
    require(hold['protocol']==inputs['protocol']==PIN and hold['inputs']==sha256(ENG/'FAULT_INPUTS.json'),
            'numerical hold')
    case,=[d for d in (private()/'ledger/incidents').glob(hold['node']+'_*') if (d/'HOLD.json').exists()]
    require(read(case/'HOLD.json')==hold and not (private()/'ledger/UNBLIND.json').exists(),'HOLD snapshot')
    src=read(private()/'segments'/case.name/'restored/CLAIM.json')['commit']
    ref=case/'TRAIN_FINGERPRINTS.json'
    data=read(ref) if ref.is_file() else json.loads(remote(env(root_for(src))+f'{PY} -B -',FROZEN.encode()))
    records=check_inputs(inputs,hold,data)
    per_role=arithmetic(hold)
    return seal(ENG/'FAILURE_ISOLATION.json',dict(protocol=PIN,status='EVIDENCE_ONLY',source=src,
                original=sha256(ENG/'HOLD_U1040.json'),reference=seal(ref,data),evidence=records,
                cached_arithmetic=per_role,additional_forward=0,additional_vjp=0,additional_updates=0,
                additional_val=0))


if __name__=='__main__':
    print(run())
