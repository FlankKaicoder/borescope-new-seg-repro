"""Validate original PCSS metadata and archives only. No train, replay or forward."""
from pathlib import Path
import json
import os
import hashlib
import tarfile

from tools.exp18.common import require, sha256, write_json_exclusive

BASE=Path(os.environ['P7_ARCH']).parent
OUT=Path(os.environ['P8_ARCH'])/'pcss'
FIELDS=('coco_sha256','initial_native_sha256','initial_decoder_sha256','initial_projection_sha256',
        'native_adamw_signature_sha256','evaluator_sha256','initialization_preseal_sha256','code_commit')


def check(i,t,receipt):
    d=next(BASE.glob(f'pcss-phase{i}-*'))
    if i==2:
        d=d/'execution-r2'
    d=d/('formal-'+t)
    v=json.loads((d/'VERIFIED.json').read_bytes())
    for k in ('sha256','archive_bytes','remote_member_manifest_sha256','arm','stage','status'):
        require(v[k]==receipt[k],k)
    require(v['status']=='VERIFIED' and v['arm']==t and v['stage']=='formal','identity')
    a=d/'evidence.tar.gz'
    manifest=d/'REMOTE_SHA256SUMS'
    require(a.stat().st_size==v['archive_bytes'] and sha256(a)==v['sha256']
            and sha256(manifest)==v['remote_member_manifest_sha256'],'archive')
    if i>2:
        require(sha256(d/'REMOTE_INVENTORY.json')==receipt['remote_inventory_sha256'],'inventory')
    m={s[66:]:s[:64] for s in manifest.read_text(encoding='utf8').splitlines()}
    require(len(m)==v['member_count'] and {x for x in m if x.endswith('.pt')}==
            {f'{t}/checkpoints/E{e:03}.pt' for e in range(0,201,5)},'state roster')
    targets={t+'/START.json',t+'/DONE.json',t+'/checkpoints/E200.receipt.json'}
    evidence={}
    with tarfile.open(a,'r:gz') as tar:
        for x in tar:
            if x.name in targets:
                raw=tar.extractfile(x).read()
                require(hashlib.sha256(raw).hexdigest()==m[x.name],'control identity')
                evidence[Path(x.name).name]=json.loads(raw)
                if len(evidence)==3:
                    break
    require(len(evidence)==3,'controls')
    proof=OUT/f'p{i}_{t}.json'
    write_json_exclusive(proof,evidence)
    return proof


def main():
    OUT.mkdir(exist_ok=True)
    rows={}
    for i,arms in ((2,('c0','c1','c2')),(3,('j0',)),(4,('j0','c0','c1','c2'))):
        a=json.loads(next(Path(f'results/pcss_phase{i}').glob('*/FINAL_ACCEPTANCE.json')).read_bytes())
        seed=142 if i==4 else 42
        for t in arms:
            receipt=(a['training_archive_receipts'][t] if i==2 else a['formal_j0'] if i==3
                     else a['training_and_smoke'][t]['formal'])
            p=OUT/f'p{i}_{t}.json'
            if not p.is_file():
                check(i,t,receipt)
            d=next(BASE.glob(f'pcss-phase{i}-*'))
            if i==2:
                d=d/'execution-r2'
            manifest=d/('formal-'+t)/'REMOTE_SHA256SUMS'
            require(sha256(manifest)==receipt['remote_member_manifest_sha256'],'manifest')
            pins={s[66:]:s[:64] for s in manifest.read_text(encoding='utf8').splitlines()}
            obj=json.loads(p.read_bytes())
            require(pins[t+'/checkpoints/E200.pt']==obj['E200.receipt.json']['sha256'] and
                    pins[t+'/checkpoints/E000.pt']==obj['START.json']['e0_checkpoint']['sha256'],'PT pins')
            x,end=obj['START.json'],obj['DONE.json']
            e200=obj['E200.receipt.json']
            require(x['arm']==end['arm']==t and x['from_fresh_coco'] and x['stage']=='formal'
                    and end['effective_updates']==e200['step']==4200 and e200['epoch']==200
                    and end['val_passes']==160 and end['amp_skips']==0 and end['status']=='TRAIN_COMPLETE'
                    and end['endpoint']['checkpoint']==e200,'native endpoint')
            if t in ('c1','c2'):
                require(sum(end['frozen_class_exposures'])=={42:22437,142:22618}[seed],'exposures')
            print(seed,t,sha256(p),flush=True)
            rows.setdefault(seed,{})[t]=dict(controls=sha256(p),archive=receipt['sha256'],
               manifest=receipt['remote_member_manifest_sha256'],states=41,
               **{k:x.get(k) for k in FIELDS})
    require(a['realized_matched_polygons']==495 and sum(a['active_pair_exposures'].values())==22618,'exposure')
    for seed,arms in rows.items():
        for k in ('coco_sha256','initial_native_sha256','native_adamw_signature_sha256','evaluator_sha256'):
            # P2 START did not yet record the native AdamW signature. Do not impute it.
            present={t:x[k] for t,x in arms.items() if x[k]}
            expected={'j0'} if seed==42 and k=='native_adamw_signature_sha256' else set(arms)
            require(set(present)==expected and len(set(present.values()))==1,str((seed,k)))
        require(arms['j0']['initial_projection_sha256'] is None and arms['c0']['initial_decoder_sha256'] is None
                and len({arms[t]['initial_projection_sha256'] for t in ('c0','c1','c2')})==1
                and arms['c2']['initial_projection_sha256'],'projection')
        require(arms['c1']['initial_decoder_sha256']==arms['c2']['initial_decoder_sha256']
                and arms['c2']['initial_decoder_sha256'],'decoder')
    write_json_exclusive(Path('results/pcss_phase8/g0/PCSS.json'),
                         dict(controls=rows,conditional_runs=0,forward=0,replay=0))


if __name__=='__main__':
    main()
