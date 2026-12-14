"""Windows-side R3 archive, candidate binding and receipt-only retention transitions."""
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.pcss_phase3.archive_index import index_lock, replace_if_stable, digest

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,strict=True))

def save(p,data):
    raw=data if isinstance(data,bytes) else (json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode()
    with p.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())

def load(p):
    return json.loads(p.read_bytes())

def csv_bytes(keys,items):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=keys)
    w.writeheader()
    w.writerows(items)
    return f.getvalue().encode()

def append(raw,items):
    keys=next(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    check(raw.endswith(b'\n') and all(set(i)==set(keys) for i in items),'Schema mismatch')
    return raw+csv_bytes(keys,items).split(b'\n',1)[1]

def material(r):
    root=r.parents[1]
    files=rows(r/'supplement/files.csv')+rows(r/'fixtures/verified/files.csv')
    packages=rows(r/'supplement/index.csv')+rows(r/'fixtures/verified/index.csv')
    v=load(r/'packets/VERIFIED.json')
    check(v['status']=='PASS' and v['members']==66,'Missing packet archive')
    name=(r/'packets'/v['archive']).relative_to(root).as_posix()
    for x in load(r/'packets/before.json'):
        files.append(dict(**x,archive=name,kind='file',link_target='',server_status='RESIDENT'))
    packages.append(dict(experiment=r.relative_to(root).as_posix(),package=name,kind='J0-E131-rebuilt',
            files=66,original_bytes=v['uncompressed_bytes'],archive_bytes=v['archive_bytes'],sha256=v['sha256'],
            verified=True,removed_files=0,resident_files=66,original_roots=' | '.join(sorted({str(Path(x['server_path']).as_posix()).split('/fixtures/')[0] for x in files if x['archive']==name})),status='VERIFIED_ARCHIVE_ONLY'))
    check(len(files)==len(set(x['server_path'] for x in files))==159 and len(packages)==4,'Member count')
    for p in packages:
        path=root/p['package']
        z=[x for x in files if x['archive']==p['package']]
        check(path.resolve(strict=True)==path and path.is_relative_to(r) and sha(path)==p['sha256'] and path.stat().st_size==int(p['archive_bytes']),'Invalid archive')
        check(len(z)==len(set(x['member'] for x in z))==int(p['files']) and sum(int(x['bytes']) for x in z)==int(p['original_bytes']),'Archive summary mismatch')
        check(all(x['server_status']=='RESIDENT' and x['server_path'].startswith('/root/p5') and x['member']==x['server_path'][1:] for x in z),'Invalid binding')
    manifest=r.parent/'pcss-phase6a-audit-20261213/SHA256SUMS'
    seal=sha(manifest)
    check(seal=='d27e0757efa64d2448e82509228c699665c6b3e29a4e405330d1b2f804fe82f5' and len(manifest.read_bytes().splitlines())==5618,'6A seal changed')
    # One local catalogue entry, not a remote file or a re-pack of the frozen inputs.
    packages.append(dict(experiment=manifest.parent.relative_to(root).as_posix(),package=manifest.relative_to(root).as_posix(),
        kind='LOCAL_DIRECTORY_MANIFEST_5618',files=1,original_bytes=manifest.stat().st_size,archive_bytes=manifest.stat().st_size,
        sha256=seal,verified=True,removed_files=0,resident_files=0,original_roots='',status='LOCAL_MANIFEST_SEAL_VERIFIED'))
    return files,packages

def publish(r):
    root=r.parents[1]
    folder=r/'index'
    files,packages=material(r)
    before=load(r/'verification/summary.json')
    check(before['status']=='PASS' and before['packages_sha256']==sha(r/'verification/packages.json'),'Phase5 verification')
    folder.mkdir()
    with index_lock(root):
        old={name:(root/name).read_bytes() for name in ('index.csv','files.csv')}
        check({k:digest(x) for k,x in old.items()}==before['index_sha256'],'Archive predecessor changed')
        incoming={x['server_path'] for x in files}
        check(not incoming.intersection(x['server_path'] for x in rows(root/'files.csv')),'Path conflict')
        check(not {x['package'] for x in packages}.intersection(x['package'] for x in rows(root/'index.csv')),'Archive conflict')
        new={'files.csv':append(old['files.csv'],files),'index.csv':append(old['index.csv'],packages)}
        report=dict(before=before['index_sha256'],after={k:digest(v) for k,v in new.items()},files=len(files),
            new_packages=packages,windows_free=shutil.disk_usage(root).free)
        for k,x in old.items():save(folder/(k+'.before'),x)
        save(folder/'PREPARED.json',report)
        done=[]
        try:
            for k,raw in new.items():
                replace_if_stable(root/k,old[k],raw)
                done.append(k)
                check((root/k).read_bytes()==raw,'Readback failed')
        except BaseException:
            for k in reversed(done):replace_if_stable(root/k,new[k],old[k])
            raise
        save(folder/'PUBLISHED.json',report)
        print('Published',report['after'])

def predecessor(root):
    p=root/'exp18/pcss-phase2-storage-governance-20261208/authorized-cleanup/publish_retention_status.py'
    check(sha(p)=='374fe6cddaea8bd5ea41687101ffc099bb5f443773192775296fdf45b61cc60a','Previous publisher changed')
    spec=importlib.util.spec_from_file_location('retention_precedent',p)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    check(lib.ROOT==root,'Publisher root discrepancy')
    return lib

def change(root,permits,confirmed,raw):
    lib=predecessor(root)
    bound={p:dict(x,archive=(root/x['archive']).as_posix()) for p,x in permits.items()}
    future,transitions,n=lib.prepare_index(raw,bound,confirmed)
    lib.validate_transition(raw,future,confirmed)
    return future,transitions,n

def freeze(r):
    root=r.parents[1]
    source=load(r/'LIVE_SWEEP.json')
    protected=load(r/'protection/PROTECTED_BEFORE.json')
    endpoints=rows(r/'protection/PROTECTED_ENDPOINTS_LIVE.csv')
    check(protected['status']=='PASS' and len(endpoints)==59 and len(protected['files'])==19402 and not source['gpu'],'Protection gate')
    check(sha(r/'protection/PROTECTED_ENDPOINTS_LIVE.csv')==protected['protected_endpoints_csv_sha256'],'Endpoint digest')
    by_path=source['inventory']
    check(len(source['old'])==462 and not any(source['old'].values()),'Historical deletion check failed')
    pub=load(r/'index/PUBLISHED.json')
    check(all(sha(root/k)==v for k,v in pub['after'].items()),'Index changed')
    idx=[x for x in rows(root/'files.csv') if x['server_path'] in by_path]
    check(len(idx)==len(set(x['server_path'] for x in idx))==len(by_path)==312,'Incomplete path bindings')
    packs=load(r/'verification/packages.json')
    packs.update({x['package']:x for x in pub['new_packages']})
    keep={x['server_path'] for x in endpoints}
    keep.update(x['server_path'] for x in load(r/'packets/before.json') if '_fu2756r2/' in x['server_path'])
    avoid={(a['device'],a['inode']) for a in protected['files'].values()}
    avoid.update((z['device'],z['inode']) for p,z in by_path.items() if p in keep)
    plans=[];holds=[]
    for x in sorted(idx,key=lambda x:x['server_path']):
        path=x['server_path'];z=by_path[path];package=packs[x['archive']]
        check(x['sha256']==z['sha256'] and int(x['bytes'])==z['bytes'] and x['server_status']=='RESIDENT','Member mismatch')
        if path in keep:
            holds.append(dict(server_path=path,reason='E131 canonical' if path.endswith('.packet') else 'formal initialization, endpoint or failure recovery',**z))
            continue
        check(path not in protected['files'] and not any(path==d or path.startswith(d+'/') for d in protected['protected_roots'])
              and (z['device'],z['inode']) not in avoid,'Protected overlap')
        check(z['physical_ok'] and z['nlink']==1 and z['device']==source['disk']['/']['device'],'Unsafe allocation')
        if path.endswith('.pt'):
            typ='smoke' if '/smoke/' in path else ('complete' if '_r3/' in path or '_lambda12/' in path else 'failed')
            check(package['status']=='PASS' and package['gzip_crc'] and package['restore'],'Missing recovery test')
        else:typ='pch' if path.endswith('.gch') else 'e131_duplicate'
        reason=dict(smoke='Closed smoke, archived with receipt',complete='Superseded intermediate, Best and Last retained',
                    failed='Earlier than forensic recovery, E130/E090 retained',pch='Closed private compiler cache, source and header retained',
                    e131_duplicate='Redundant regenerated J0 batch, byte-identical R2 remains online')[typ]
        plans.append(dict(server_path=path,mount='/',source=typ,dependency=reason,archive=x['archive'],member=x['member'],
            archive_sha256=package['sha256'],archive_verified='PATH_SIZE_SHA256_VERIFIED',**z))
    check(Counter(x['source'] for x in plans)==dict(smoke=30,complete=154,failed=42,pch=9,e131_duplicate=42),'Category drift')
    check(len({(x['device'],x['inode']) for x in plans})==len(plans),'Repeated inode')
    keys=sorted(set().union(*(x.keys() for x in plans)))
    payload=csv_bytes(keys,plans)
    permits={x['server_path']:x for x in csv.DictReader(io.StringIO(payload.decode()))}
    raw=(root/'files.csv').read_bytes()
    next_raw,_,n=change(root,permits,set(permits),raw)
    gate=dict(status='PASS',manifest_sha256=digest(payload),count=len(plans),files_before=n,prospective_sha256=digest(next_raw),
        index=pub['after'],protected_sha256=sha(r/'protection/PROTECTED_BEFORE.json'),allocated=sum(x['allocated_bytes'] for x in plans),
        inventory_sha256=sha(r/'LIVE_SWEEP.json'),protected_endpoint_sha256=protected['protected_endpoints_csv_sha256'])
    dest=r/'authorized-cleanup'
    dest.mkdir()
    save(r/'maximum_candidates.csv',payload)
    save(r/'conservative_candidates.csv',csv_bytes(keys,[x for x in plans if x['source'] in ('complete','smoke')]))
    save(r/'protected_inventory.csv',csv_bytes(sorted(set().union(*(x.keys() for x in holds))),holds))
    save(dest/'AUTHORIZED_MANIFEST.csv',payload)
    save(dest/'GATE.json',gate)
    print(gate)

def retain(r,cache=False):
    root=r.parents[1]
    dest=r/('cache-cleanup' if cache else 'authorized-cleanup')
    proof_dir=r/('final-protection' if cache else 'protection')
    ledger=r/('cache-index' if cache else 'index')
    gate=load(dest/'GATE.json')
    manifest=dest/'AUTHORIZED_MANIFEST.csv'
    check(sha(manifest)==gate['manifest_sha256'],'Manifest drift')
    permits={x['server_path']:x for x in rows(manifest)}
    proof=rows(dest/'per_item_deletion_receipt.csv')
    check(len(permits)==len(proof)==gate['count'] and set(permits)=={x['server_path'] for x in proof},'Retention roster')
    obs=load(dest/'INDEPENDENT_POST_DELETE_CANDIDATES.json')
    check(load(dest/'ARCHIVES_AFTER.json')['status']==load(proof_dir/'PROTECTED_INDEPENDENT_DIFF.json')['status']=='PASS','Postcheck missing')
    confirmed=set()
    for x in proof:
        path=x['server_path']
        check(x['manifest_sha256']==gate['manifest_sha256'] and all(x[k]==permits[path][k] for k in ('archive','member','bytes','sha256','inode','device','archive_sha256')),'Receipt drift')
        check(x['status'] in ('DELETED','SKIPPED') and (x['status']=='DELETED')==(not obs['paths'][path]['present']),'Reconciliation required')
        if x['status']=='DELETED':
            check(x['before_present']==x['post_absent']=='True' and x['execution_utc'],'Missing completion')
            confirmed.add(path)
    with index_lock(root):
        check(all(sha(root/k)==v for k,v in gate['index'].items()),'Predecessor changed')
        old=(root/'files.csv').read_bytes()
        future,items,n=change(root,permits,confirmed,old)
        if len(confirmed)==len(permits):check(digest(future)==gate['prospective_sha256'],'Preview drift')
        report=dict(before_sha256=digest(old),after_sha256=digest(future),rows=n,deleted=len(items),
            by_package=Counter(x['archive'] for x in items),package_index_sha256=gate['index']['index.csv'],
            receipt_sha256=sha(dest/'per_item_deletion_receipt.csv'),manifest_sha256=sha(manifest))
        save(ledger/'files.csv.before_retention',old)
        save(ledger/'ROW_TRANSITIONS.csv',csv_bytes(list(items[0]),items))
        save(ledger/'TRANSITION_PREPARED.json',report)
        replace_if_stable(root/'files.csv',old,future)
        check((root/'files.csv').read_bytes()==future and sha(root/'index.csv')==report['package_index_sha256'],'Retention readback failed')
        save(ledger/'RETENTION_STATUS_UPDATE.json',report)
        print('Retention published',report['deleted'],report['after_sha256'])

if __name__=='__main__':
    check(not sys.flags.optimize,'Run without -O')
    {'publish':publish,'freeze':freeze,'retain':retain,'retain-cache':lambda r:retain(r,True)}[sys.argv[1]](Path(sys.argv[2]).resolve(strict=True))
