"""Windows. Authenticate both archived J0 arms, without deserialization or re-evaluation."""
import csv
import hashlib
import tarfile
import json
import os
from .policy import read, seal, sha256, require, private, SOURCE, OUT, TRACK, NUMERIC, PLAN, digest, PIN

PINS = {
    42: ('pcss-phase3-pair-ablation-20261208','418f798e04449294347f33f8d753fab7f72f00e577ae4f86406d3bd6f20dabf0',
         'e384b31727a907311185fceb6a734c861d941bb733b7863e08209faba074500c'),
    142: ('pcss-phase4-seed142-20261208','d45eebcd29a082bd3e6373a28c5e18f6fd394d15c6f19909bb40d98a173e8373',
          '1d71b0f1c4e77eb27715372e80d3fb8745fa933c20379eebdc8ec93c567d3660')}


def verify(seed):
    name, packet, pin = PINS[seed]
    root = private().parent/name/'formal-j0'
    arc, idx = root/'evidence.tar.gz', root/'REMOTE_SHA256SUMS'
    require(sha256(idx)==pin and sha256(arc)==packet, 'primary SHA')
    table = {p:s for s,p in (x.split('  ',1) for x in idx.read_text().splitlines())}
    require(len(table)==2848 and all('test' not in k.lower() and
            (k.startswith('j0/') or k in ('j0.stdout.log','j0.stderr.log')) for k in table), 'scope')
    expected = {f'j0/checkpoints/E{i:03}.pt' for i in range(0,201,5)}
    require(expected=={k for k in table if k.endswith('.pt')}, 'checkpoint set')
    epochs = [e for s,e in PLAN['historic_val'] if s==seed]
    want = {f'j0/checkpoints/E{e:03}.pt' for e in [0,5,*epochs]}
    where = private()/'history'/str(seed)
    where.mkdir(exist_ok=True)
    seen = set()
    with tarfile.open(arc,'r|gz',bufsize=1048576) as t:
        for x in t:
            if x.isdir():
                continue
            k=x.name
            require(x.isfile() and k in table and k not in seen, 'unexpected member')
            src=t.extractfile(x)
            data=src.read()
            require(len(data)==x.size and hashlib.sha256(data).hexdigest()==table[k], k)
            seen.add(k)
            if k in want or k in ('j0/steps.jsonl','j0/START.json','j0/DONE.json'):
                dest=where/k.split('/')[-1]
                if not dest.exists():
                    with dest.open('xb') as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                require(sha256(dest)==table[k], 'restore')
    require(seen==table.keys(), 'incomplete archive')
    rows=[json.loads(x) for x in (where/'steps.jsonl').read_bytes().splitlines()]
    require(len(rows)==4200 and all(r['step']==i and r['adamw_calls']==1 and r['amp_skips']==0
            for i,r in enumerate(rows,1)), 'old clocks')
    inputs=[[r[k] for k in TRACK] for r in rows]
    ref=dict(seed=seed, inputs=inputs, numerical=[{k:r[k] for k in NUMERIC} for r in rows[:105]],
             states={p.split('/')[-1]:table[p] for p in want},val={})
    with (SOURCE/'results/pcss_phase4/seed142_h200_20261208/comparison/val_overall_by_epoch.csv').open(encoding='utf-8-sig') as f:
        rr=[r for r in csv.DictReader(f) if r['seed']==str(seed) and r['arm']=='j0' and r['job']=='MASTER_STANDARD']
    best=max(rr,key=lambda r:(float(r['native_mask_ap50_95'])+float(r['native_box_ap50_95']),int(r['epoch'])))
    require(len(rr)==40 and sorted({int(best['epoch']),200})==epochs,'frozen endpoints')
    for e in epochs:
        r=next(r for r in rr if int(r['epoch'])==e)
        file=f'validation_{e:03}_MASTER_STANDARD.json'
        prefix='pcss_phase3/seed42_h200_20261208/evidence/val_' if seed==42 else 'pcss_phase4/seed142_h200_20261208/evidence/j0_val_'
        p=SOURCE/'results'/(prefix+file)
        require(sha256(p)==r['val_receipt_sha256']==table['j0/val/'+file] and
                r['checkpoint_sha256']==table[f'j0/checkpoints/E{e:03}.pt'], 'old endpoint identity')
        ref['val'][str(e)]=read(p)
    return dict(seed=seed, archive=packet, manifest=pin, members=len(seen), checkpoints=len(expected),
                input_digest=digest(inputs), reference_sha=seal(where/'reference.json',ref), targets=epochs)


if __name__=='__main__':
    print(seal(OUT/'HISTORY.json',dict(protocol=PIN, archives=[verify(s) for s in PINS])))
