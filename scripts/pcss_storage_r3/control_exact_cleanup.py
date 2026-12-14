"""Drive and durably acknowledge the exact authorized borescope7 deletions."""
import argparse
import base64
import csv
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

REMOTE=Path(__file__).with_name("remote_exact_unlink.py")
RUN=Path(os.environ['R3_JOB']).resolve(strict=True)/'authorized-cleanup'
AUDIT = RUN.parent
ROOT = AUDIT.parents[1]
MANIFEST_SHA = '024981fba988860c8dd93539062560380273f84c4ab499da1847b40e4f5de32e'
FIELDS = ('bytes', 'allocated_bytes', 'device', 'inode', 'nlink', 'mtime_ns', 'ctime_ns')
MOUNTS = ('/', '/root/autodl-tmp')
PYTHON = '/root/miniconda3/bin/python -B'


def require(value, label):
    if not value:
        raise ValueError(label)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as h:
        return list(csv.DictReader(h))


def load(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf-8', newline='\n') as h:
        json.dump(data, h, ensure_ascii=False, indent=2)
        h.write('\n')
        h.flush()
        os.fsync(h.fileno())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stamp(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def protection():
    source = AUDIT/'protection/PROTECTED_ENDPOINTS_LIVE.csv'
    gate=load(RUN/'GATE.json')
    require(sha(source)==gate['protected_endpoint_sha256'],'Endpoint digest')
    a=rows(source)
    a.extend(x for p in ('supplement','fixtures/verified') for x in rows(AUDIT/p/'files.csv')
             if not x['server_path'].endswith('.gch'))
    a.extend(x for x in load(AUDIT/'packets/before.json') if '_fu2756r2/' in x['server_path']
             or x['server_path'].endswith('manifest.json'))
    data=[dict(server_path=x['server_path'],sha256=x['sha256'],**{k:int(x[k]) for k in ('bytes','device','inode','nlink')}) for x in a]
    require(len(data)==167 and hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
            =='2857cb96fd0591a00539da5ad13b7a933689d4a607693064a253e3feba12765c','Protected roster drift')
    return data


def dependency_gate():
    path=RUN/'GATE.json'
    require(sha(path)=='e805fd0f07a3ca8874c7e58b08b762ded402d837c3c4fdf1136b77be2d986b60','Gate changed')
    gate=load(path)
    require(gate['status']=='PASS' and gate['manifest_sha256']==MANIFEST_SHA and gate['count']==277,'Scope')
    require(all(sha(ROOT/k)==v for k,v in gate['index'].items()),'Archive index changed')
    require(sha(AUDIT/'protection/PROTECTED_BEFORE.json')==gate['protected_sha256'] and
            sha(AUDIT/'LIVE_SWEEP.json')==gate['inventory_sha256'],'Evidence changed')
    return sha(path)


def inputs():
    original = AUDIT / 'maximum_candidates.csv'
    frozen = RUN / 'AUTHORIZED_MANIFEST.csv'
    require(sha(original) == sha(frozen) == MANIFEST_SHA, 'Approved CSV no longer matches frozen bytes')
    all_rows = rows(frozen)
    require(len(all_rows) == len({r['server_path'] for r in all_rows}) == 277, 'Unexpected candidate count')
    retained = protection()
    require({r['server_path'] for r in all_rows}.isdisjoint(r['server_path'] for r in retained),
            'Candidate overlaps a protected checkpoint')
    return frozen, all_rows, retained


def matching_member(row, evidence):
    return (row['sha256'] == evidence['sha256'] and int(row['bytes']) == int(evidence['bytes']) and
            Path(row['archive']) == Path(evidence['archive']) and
            row['archive_sha256'] == evidence['archive_sha256'] and row['member'] == evidence['member'] and
            evidence['observed_sha256'] == row['sha256'] and evidence['observed_bytes'] == int(row['bytes']))


def local_preflight(candidates):
    p = RUN / 'LOCAL_ARCHIVE_PREFLIGHT.json'
    data = load(p)
    require(data['csv_sha256'] == MANIFEST_SHA and data['row_count'] == 277 and
            set(data['item_by_path']) == {r['server_path'] for r in candidates}, 'Archive receipt scope different')
    packages = {Path(pkg['archive']):pkg for pkg in data['packages']}
    skips = {}
    for r in candidates:
        path = r['server_path']
        item = data['item_by_path'][path]
        if item['status'] != 'PASS' or not matching_member(r, item):
            skips[path] = 'The target member did not pass fresh local archive verification.'
        elif Path(r['archive']) not in packages or not archive_unchanged(r, packages):
            skips[path] = 'The referenced local package did not pass verification or its file stamp changed.'
    return skips, packages, sha(p)


def archive_unchanged(row, packages):
    path = Path(row['archive'])
    try:
        pkg = packages[path]
        return (pkg['sha256'] == row['archive_sha256'] and pkg.get('package_sha256_verified', True) and
                Path(pkg['archive_path']) == (ROOT / path).resolve(strict=True) and
                pkg.get('stamp') == stamp(ROOT / path))
    except (OSError, KeyError, TypeError):
        return False


def ssh():
    alias=os.environ['R3_KEY']
    require(sha(REMOTE)=='623b5cb7cec4ba5bb0c6ae7341381a79398dd85b1c1ad17f016f51cbc3850696','Remote program changed')
    import zlib
    source="import base64,zlib;exec(zlib.decompress(base64.b64decode(%r)))"%base64.b64encode(zlib.compress(REMOTE.read_bytes())).decode()
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', '-o', 'HostKeyAlias=' + alias,
            '-o', 'StrictHostKeyChecking=yes', '-o', 'UpdateHostKeys=no', 'borescope7',
            PYTHON + ' -c ' + shlex.quote(source)]


def plan(mode, frozen, retained, skips=None):
    return {'action': mode, 'manifest_b64': base64.b64encode(frozen.read_bytes()).decode('ascii'),
            'retained':retained, 'local_skips':skips or {}}


def read_only(dest):
    frozen, candidates, retained = inputs()
    request = json.dumps(plan('read_only', frozen, retained), ensure_ascii=True) + '\n'
    for i in range(3):
        result = subprocess.run(ssh(), input=request, encoding='utf-8', capture_output=True, timeout=240)
        if result.returncode == 0:
            break
        if i == 2:
            raise RuntimeError(f'Read-only SSH returned {result.returncode}: {result.stderr} {result.stdout}')
    report = json.loads(result.stdout)
    require(report['manifest_sha256'] == MANIFEST_SHA and report['event'] == 'readonly',
            'Read-only confirmation has wrong identity')
    require(set(report['paths']) == {x['server_path'] for x in candidates}, 'Read-only paths differ')
    require({x['server_path']:x['sha256'] for x in report['protected']} ==
            {x['server_path']:x['sha256'] for x in retained}, 'Read-only protected assets differ')
    report['present']=sum(v['present'] for v in report['paths'].values())
    report['absent']=len(candidates)-report['present']
    if dest.name=='BEFORE_READONLY.json':
        require(report['absent']==0 and all(report['paths'][x['server_path']]['identity']=={k:int(x[k]) for k in FIELDS}
                for x in candidates),'Preflight identity changed')
    save(dest, report)
    print(f'Read-only location snapshot saved to {dest.name}', flush=True)


def dry_run(dest):
    frozen,candidates,retained=inputs()
    dependency_gate()
    payload=json.dumps(plan('dry_run',frozen,retained))+'\n'
    proc=subprocess.run(ssh(),input=payload,encoding='utf-8',capture_output=True,timeout=420)
    require(proc.returncode==0,proc.stderr+proc.stdout)
    report=json.loads(proc.stdout)
    require(report['event']=='dry_run' and report['checked']==len(candidates) and report['protected']==len(retained)
            and not report['gpu'] and report['manifest_sha256']==MANIFEST_SHA,'Dry-run failed')
    save(dest,report)
    print(report)


def retry_skips(candidates, journals):
    final = {}
    for path in journals:
        for line in (RUN / path / 'EVENTS.jsonl').read_bytes().splitlines():
            e = json.loads(line)
            require(e['manifest_sha256'] == MANIFEST_SHA, 'Prior attempt uses another whitelist')
            if e['event'] not in ('skip','deleted') or e.get('stage')=='carry':
                continue
            n=e['number']
            require(1<=n<=len(candidates), 'Prior attempt item invalid')
            expected=candidates[n-1]['server_path']
            actual=e['original']['server_path'] if e['event']=='deleted' else e['server_path']
            require(expected==actual, 'Prior attempt path binding mismatch')
            ending=final.get(expected)
            require(not ending or ending['event']!='deleted', 'Prior attempt retried a deletion')
            final[expected]=e
    skips={}
    for path,e in final.items():
        if e['event']=='deleted':
            require(e['path_absent'] and e['parent_fsync'], 'Prior deletion requires independent reconciliation')
            skips[path]='Prior attempt: confirmed deletion; preserved existing receipt.'
        else:
            skips[path]='Prior attempt: previous anomaly; retained.'
    require(len(skips)<len(candidates), 'No remaining candidates cleared for a fresh check')
    return skips


def run_exec(out, journals):
    frozen, all_rows, retained = inputs()
    dependency_sha = dependency_gate()
    skips, packages, local_sha = local_preflight(all_rows)
    require(not skips and load(RUN/'LOCAL_ARCHIVE_PREFLIGHT.json')['status']=='PASS','Archive gate')
    require(load(RUN/'BEFORE_READONLY.json')['present']==277 and load(RUN/'DRY_RUN.json')['manifest_sha256']==MANIFEST_SHA,
            'Read-only proofs incomplete')
    skips.update(retry_skips(all_rows,journals))
    out.mkdir(exist_ok=False)
    save(out / 'EXECUTION_BINDING.json', {
        'manifest_sha256':MANIFEST_SHA, 'retained_exact':len(retained),'local_preflight_sha256':local_sha,
        'dependency_preflight_sha256':dependency_sha,'remote_script_sha256':sha(REMOTE),
        'preapproved_skips':skips})
    with (out/'ssh.stderr.log').open('xb') as err, (out/'EVENTS.jsonl').open('x',encoding='utf-8',newline='\n') as journal:
        with subprocess.Popen(ssh(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                              encoding='utf-8', bufsize=1) as proc:
            def send(value):
                proc.stdin.write(json.dumps(value, ensure_ascii=True) + '\n')
                proc.stdin.flush()

            send(plan('execute_r3_277', frozen, retained, skips))
            nonce = None
            progressed = set()
            ready = closure = None
            current_intent = None
            for incoming in proc.stdout:
                event = json.loads(incoming)
                require(event.get('manifest_sha256') == MANIFEST_SHA, 'Server event has different manifest hash')
                journal.write(json.dumps(event, ensure_ascii=True,separators=(',',':')) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                kind = event['event']
                if kind == 'ready':
                    require(nonce is None and event['candidates'] == len(all_rows), 'Invalid ready event')
                    require(sha(RUN/'GATE.json') == dependency_sha and
                            sha(RUN/'LOCAL_ARCHIVE_PREFLIGHT.json') == local_sha, 'Preflight binding changed')
                    require({x['server_path']:x['sha256'] for x in event['protected']} ==
                            {x['server_path']:x['sha256'] for x in retained}, 'Protected files differ')
                    nonce = event['nonce']
                    ready = event
                    save(out/'DISK_BEFORE.json', event['disk_before'])
                    send(dict(ack='ready', nonce=nonce, manifest_sha256=MANIFEST_SHA))
                elif kind in ('intent','skip','deleted'):
                    require(nonce is not None, 'Per-item event before ready ack')
                    num = event['number']
                    require(1 <= num <= len(all_rows) and num not in progressed, 'Invalid item number')
                    row = all_rows[num-1]
                    if kind in ('intent','deleted'):
                        actual = event['original']
                        require(actual['server_path'] == row['server_path'] and actual['sha256'] == row['sha256'] and
                                all(actual[k] == int(row[k]) for k in FIELDS), 'Server content or metadata proof differs')
                    if kind == 'intent':
                        require(current_intent is None and event['nonce'] == nonce and row['server_path'] not in skips,
                                'Invalid item intent')
                        current_intent = num
                        ack = 'intent' if archive_unchanged(row,packages) else 'skip'
                        journal.write(json.dumps({'event':'local_ack','ack':ack,'number':num,
                                                  'server_path':row['server_path'],
                                                  'manifest_sha256':MANIFEST_SHA})+'\n')
                        journal.flush()
                        os.fsync(journal.fileno())
                        send(dict(ack=ack,nonce=nonce,number=num,path=row['server_path']))
                    else:
                        if kind == 'skip':
                            require(event['server_path'] == row['server_path'], 'Invalid skipped path')
                        else:
                            require(current_intent == num, 'Unacknowledged deletion')
                        current_intent = None
                        progressed.add(num)
                        if num % 50 == 0:
                            print(f'{num}/{len(all_rows)} inspected',flush=True)
                elif kind == 'complete':
                    require(len(progressed)==len(all_rows), 'Premature closure')
                    closure = event
                    save(out/'DISK_AFTER.json', event['disk_after'])
                elif kind != 'hold':
                    raise ValueError(f'Unexpected remote event {kind}')
            exit_code = proc.wait()
    save(out/'EXECUTION_OUTCOME.json', {
        'exit_code':exit_code,'ready':ready is not None,'closure':closure is not None,
        'processed':len(progressed),'manifest_sha256':MANIFEST_SHA,'unresolved_intent':current_intent})
    if exit_code or not closure:
        raise RuntimeError(f'Server session did not complete: {exit_code}. Check journal and read-only state.')
    print(f'{closure["deleted_count"]} deleted, {closure["skipped_count"]} skipped',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('read-only','dry-run','execute'))
    parser.add_argument('destination')
    parser.add_argument('--resume',nargs='*',default=[])
    args = parser.parse_args()
    dest = RUN / args.destination
    require(dest.parent == RUN, 'Destination must be a direct child of cleanup audit')
    if args.mode=='execute':
        run_exec(dest,args.resume)
    elif args.mode=='dry-run':
        dry_run(dest)
    else:
        read_only(dest)
