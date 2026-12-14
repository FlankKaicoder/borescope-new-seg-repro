"""Join the durable execution journal to an independent server readback."""
import argparse
import csv
import json
from pathlib import Path

from control_exact_cleanup import MANIFEST_SHA, MOUNTS, RUN, inputs, load, require, save

parser = argparse.ArgumentParser()
parser.add_argument('attempt', nargs='+')
args = parser.parse_args()
attempts = [RUN / item for item in args.attempt]
_, all_rows, retained = inputs()
before = load(RUN/'BEFORE_READONLY.json')
after = load(RUN/'POST_DELETE_READONLY_CHECK.json')
require(before['manifest_sha256'] == after['manifest_sha256'] == MANIFEST_SHA, 'Read-only proof seal mismatch')
require(before['protected'] == after['protected'], 'Protected endpoint changed')
require(not after['gpu_compute'] and not after['usage']['jobs'], 'New training detected')
secondary = load(RUN/'INDEPENDENT_POST_DELETE_CANDIDATES.json')
require(secondary['manifest_sha256'] == MANIFEST_SHA and
        {p: r['present'] for p,r in secondary['paths'].items()} ==
        {p: r['present'] for p,r in after['paths'].items()},
        'Independent exact candidate existence scans disagree')

events = [json.loads(line) for attempt in attempts for line in (attempt/'EVENTS.jsonl').read_bytes().splitlines()]
require(all(e['manifest_sha256']==MANIFEST_SHA for e in events), 'Unexpected event identity')
ready = next(e for e in events if e['event']=='ready')
closure = next((e for e in reversed(events) if e['event']=='complete'),None)
validated_deletes = set()
for attempt in attempts:
    intent = {}
    acknowledged = set()
    for line in (attempt/'EVENTS.jsonl').read_bytes().splitlines():
        e = json.loads(line)
        if e['event'] == 'intent':
            observed = e['original']
            planned = all_rows[e['number'] - 1]
            require(observed['server_path'] == planned['server_path'] and observed['sha256'] == planned['sha256']
                    and all(observed[k] == int(planned[k]) for k in
                            ('bytes','allocated_bytes','device','inode','nlink','mtime_ns','ctime_ns')),
                    'Intent did not bind the authorized stable file')
            intent[e['number']] = observed
        elif e['event'] == 'local_ack' and e['ack'] == 'intent':
            n = e['number']
            require(n in intent and e['server_path'] == intent[n]['server_path'], 'Invalid local acknowledgement')
            acknowledged.add(n)
        elif e['event'] == 'deleted':
            n = e['number']
            require(n not in validated_deletes and n in acknowledged and intent[n] == e['original']
                    and e['directory_retained'] and e['parent_fsync'] and e['path_absent'],
                    'Deletion lacks exact intent or durability evidence')
            validated_deletes.add(n)
final_by_no = {}
for e in events:
    if e['event'] not in ('deleted','skip') or e.get('stage')=='carry':
        continue
    number=e['number']
    prior=final_by_no.get(number)
    require(not prior or prior['event']!='deleted', 'Deletion repeated across execution attempts')
    final_by_no[number]=e
out = []
for num,row in enumerate(all_rows,1):
    path = row['server_path']
    e = final_by_no.get(num,{})
    vanished = not after['paths'][path]['present']
    compiled = {k:row[k] for k in ('server_path','mount','sha256','bytes','allocated_bytes',
                                  'inode','device','archive','member','archive_sha256')}
    compiled.update(number=num,manifest_sha256=MANIFEST_SHA,post_absent=vanished,
                    before_present=before['paths'][path]['present'],execution_utc=e.get('utc',''))
    if e.get('event') == 'deleted' and num in validated_deletes and compiled['before_present'] and vanished:
        compiled.update(status='DELETED',detail='')
    elif e.get('event') == 'skip' and not vanished:
        compiled.update(status='SKIPPED',detail=e['stage']+' '+e['reason'])
    else:
        compiled.update(status='UNVERIFIED',detail='No verified deletion receipt with matching independent readback.')
    out.append(compiled)

columns=('number','server_path','status','manifest_sha256','post_absent','before_present','mount','sha256',
         'bytes','allocated_bytes','device','inode','archive','member','archive_sha256','execution_utc','detail')
def table(path,table_rows):
    with path.open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        writer.writerows(table_rows)

confirmed = [r for r in out if r['status']=='DELETED']
exceptions = [r for r in out if r['status']!='DELETED' or not r['before_present']]
table(RUN/'per_item_deletion_receipt.csv',out)
table(RUN/'EXCEPTIONS.csv',exceptions)
history=[]
for attempt in attempts:
    for line in (attempt/'EVENTS.jsonl').read_bytes().splitlines():
        e=json.loads(line)
        if e['event']=='skip' and e.get('stage')!='carry':
            r=out[e['number']-1]
            history.append(dict(attempt=attempt.name,server_path=e['server_path'],reason=e['reason'],
                                stage=e['stage'],execution_utc=e['utc'],final_status=r['status']))
with (RUN/'INTERIM_SKIPS.csv').open('x',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=('attempt','server_path','reason','stage','execution_utc','final_status'))
    writer.writeheader()
    writer.writerows(history)
measurement = {}
for mount in MOUNTS:
    start = ready['disk_before'][mount]
    finish = after['disk'][mount]
    in_session = closure['disk_after'][mount] if closure else None
    scoped = [r for r in confirmed if r['mount']==mount]
    require(start['device']==finish['device'], 'Mount device identity changed')
    expected=sum(int(r['allocated_bytes']) for r in scoped)
    measurement[mount] = {
        'before':start, 'after_in_session':in_session, 'after_independent':finish,
        'deleted_count':len(scoped), 'confirmed_deleted_allocated_bytes':expected,
        'measured_available_increase_bytes':finish['available_bytes']-start['available_bytes'],
        'in_session_increase_bytes':in_session['available_bytes']-start['available_bytes'] if in_session else None,
        'drift_after_closure_bytes':finish['available_bytes']-in_session['available_bytes'] if in_session else None,
    }

report=dict(
    manifest_sha256=MANIFEST_SHA, authorized_count=len(out), deleted_count=len(confirmed),
    skipped_count=sum(r['status']=='SKIPPED' for r in out), exception_count=len(exceptions),
    measured_mounts=measurement, before_utc=ready['utc'], after_utc=after['utc'],
    protected_exact_verified=len(retained), permitted_removed_paths_only=True,
    actual_by_source={label:sum(r['status']=='DELETED' for r, candidate in zip(out, all_rows,strict=True)
                               if candidate['source']==label) for label in sorted({r['source'] for r in all_rows})},
    independent_secondary_counts={key:secondary.get(key) for key in ('present','absent','utc')},
    attempt_directories=[p.name for p in attempts],
    interim_visibility_skips=sum(e['event']=='skip' and e.get('stage')=='server_file' and
                                 e.get('reason','').startswith('Process use/dependency check') for e in events),
)
save(RUN/'DISK_AND_EXECUTION_SUMMARY.json',report)
print(json.dumps(report,ensure_ascii=False))
