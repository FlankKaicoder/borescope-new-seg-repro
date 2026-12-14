"""Offline audit of both storage journals and the exact two catalogue transitions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from governance import check, rows, load, sha, save, predecessor, digest

BATCHES = [
    ("authorized-cleanup","index","024981fba988860c8dd93539062560380273f84c4ab499da1847b40e4f5de32e",277),
    ("cache-cleanup","cache-index","b84f5e3bfed13334d895f1d0fd19f780446e5ce229ef45d90807c12297291fdd",2861),
]

def audit(r):
    root=r.parents[1]
    history=predecessor(root)
    seen=set()
    volumes={}
    archive_set=set()
    proof=[]
    reports=[]
    first=load(r/'index/PUBLISHED.json')
    expected=first['after']['files.csv']
    package_hash=first['after']['index.csv']
    old=r/'index/files.csv.before'
    check(sha(old)==first['before']['files.csv'] and sha(r/'index/index.csv.before')==first['before']['index.csv'],'Backup drift')
    check((r/'index/files.csv.before_retention').read_bytes().startswith(old.read_bytes()),'Unexpected index rewrite')
    check((root/'index.csv').read_bytes().startswith((r/'index/index.csv.before').read_bytes()),'Package predecessor drift')
    check(sha(root/'index.csv')==package_hash,'Package index drift')
    protection=load(r/'final-protection/PROTECTED_INDEPENDENT_DIFF.json')
    before=load(r/'protection/PROTECTED_BEFORE.json')
    check(protection['status']=='PASS' and not protection['changed'] and protection['snapshot_sha256']==before['snapshot_sha256'],'Protected difference')
    check(protection['before_sha256']==sha(r/'protection/PROTECTED_BEFORE.json') and
          protection['after_sha256']==sha(r/'final-protection/PROTECTED_AFTER.json'),'Snapshot mismatch')
    for i,(folder,ledger,seal,expected_count) in enumerate(BATCHES):
        d=r/folder
        receipt=d/'per_item_deletion_receipt.csv'
        manifest=d/'AUTHORIZED_MANIFEST.csv'
        check(sha(manifest)==seal,'Manifest seal')
        x=load(d/'DISK_AND_EXECUTION_SUMMARY.json')
        journal=load(r/ledger/'RETENTION_STATUS_UPDATE.json')
        check(journal['receipt_sha256']==sha(receipt) and journal['before_sha256']==expected and
              journal['manifest_sha256']==x['manifest_sha256']==seal,'Receipt seal')
        plans=rows(manifest)
        done=rows(receipt)
        check(len(plans)==len(done)==x['deleted_count']==expected_count and x['exception_count']==0,'Count mismatch')
        obs=load(d/'INDEPENDENT_POST_DELETE_CANDIDATES.json')
        check(obs['absent']==expected_count and obs['manifest_sha256']==seal,'Absence probe')
        if not i:
            last=load(d/'FINAL_READONLY.json')
            check(last['absent']==expected_count and last['protected']==obs['protected'],'Final check')
        else:
            check(obs['protected']==last['protected'],'Retained identities changed')
        archived=load(d/'ARCHIVES_AFTER.json')
        check(archived['status']=='PASS' and archived['preflight_sha256']==sha(d/'LOCAL_ARCHIVE_PREFLIGHT.json'),'Archive receipt')
        packages={a['archive']:a['sha256'] for a in archived['files'] if a['status']=='PASS'}
        archive_set.update(packages)
        groups=Counter()
        totals=Counter()
        removed=set()
        for plan,event in zip(plans,done,strict=True):
            p=plan['server_path']
            check(p not in seen and p not in before['files'] and event['status']=='DELETED' and
                  event['before_present']==event['post_absent']=='True' and not obs['paths'][p]['present'],'Disposition')
            check(all(event[k]==plan[k] for k in ('server_path','device','inode','bytes','allocated_bytes','sha256',
                                                  'member','archive','archive_sha256')),'Wrong identity')
            check(event['manifest_sha256']==seal and packages[plan['archive']]==plan['archive_sha256'],'Member binding')
            removed.add(p)
            seen.add(p)
            groups[plan['source']]+=1
            totals[plan['source']]+=int(plan['allocated_bytes'])
        check(groups==x['actual_by_source'],'Category drift')
        original=r/ledger/'files.csv.before_retention'
        revised=(r/'cache-index/files.csv.before_retention') if not i else (root/'files.csv')
        check(sha(original)==expected and sha(revised)==journal['after_sha256'],'Catalogue transition')
        history.validate_transition(original.read_bytes(),revised.read_bytes(),removed)
        expected=journal['after_sha256']
        for mount,values in x['measured_mounts'].items():
            role='system' if mount=='/' else 'data'
            entry=volumes.setdefault(role,dict(before=values['before']['available_bytes'],total=values['before']['total_bytes']))
            if 'after' in entry:check(entry['after']==values['before']['available_bytes'],'Inter-batch drift')
            entry['after']=values['after_independent']['available_bytes']
            entry['net']=entry['after']-entry['before']
        proof.append(dict(manifest_sha256=seal,receipt_sha256=sha(receipt),archive_packages=len(packages),
            deleted=len(removed),skipped=x['skipped_count'],exceptions=x['exception_count'],before=x['before_utc'],
            after=obs['utc'],allocated=sum(totals.values()),protection_at_execution=x['protected_exact_verified']))
        reports.extend(dict(batch=i+1,category=k,files=v,allocated_bytes=totals[k]) for k,v in groups.items())
    check(volumes['system']['net']==sum(x['allocated'] for x in proof) and volumes['data']['net']==0,'Disk mismatch')
    check(len(rows(root/'index.csv'))==916 and len(rows(root/'files.csv'))==156584,'Index size mismatch')
    check(len(archive_set)==39 and len(seen)==3138,'Archive or deletion coverage')
    for item in first['new_packages']:
        check(sha(root/item['package'])==item['sha256'],'Supplement or Phase 6A seal drift')
    verification=load(r/'verification/summary.json')
    cache=load(r/'cache-verification/verified/summary.json')
    check(cache['status']==verification['status']=='PASS','Package audit')
    return dict(task='PCSS-STORAGE-R3-20261214',status='PASS',volumes=volumes,deleted=len(seen),batches=proof,
        categories=reports,affected_archives=len(archive_set),protection=dict(files=protection['protected_file_count'],
        directories=protection['protected_root_count'],endpoints=protection['protected_endpoint_count'],
        difference_count=len(protection['changed']),cpu_load=protection['cpu_load']),phase5_packages=verification['packages'],
        restored_checkpoints=verification['restored'],new_packages=4,new_members=first['files'],new_local_manifest=1,
        archive_bytes=sum(int(x['archive_bytes']) for x in first['new_packages'][:-1]),
        held_failure_caches=len(rows(r/'cache-holds.csv')),known_retained=load(r/'HISTORIC_HOLDS.json')['summary'],
        index_sha256=package_hash,files_sha256=expected,training_started=0,model_inference=0,test_asset_reads=0)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('private',type=Path)
    ap.add_argument('--publish',type=Path)
    args=ap.parse_args()
    summary=audit(args.private.resolve(strict=True))
    if args.publish:
        save(args.publish,summary)
    print(summary['status'],summary['volumes'],summary['deleted'])
