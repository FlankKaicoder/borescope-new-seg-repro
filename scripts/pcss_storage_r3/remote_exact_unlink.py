"""Exact borescope7 cleanup. The byte-pinned CSV is the only unlink allowlist."""
import base64
import csv
from collections import Counter
import datetime
import hashlib
import io
import json
import os
import pwd
import re
import secrets
import select
import stat
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

MANIFEST_SHA = '024981fba988860c8dd93539062560380273f84c4ab499da1847b40e4f5de32e'
RETAINED_SHA = '2857cb96fd0591a00539da5ad13b7a933689d4a607693064a253e3feba12765c'
FIELDS = ('bytes', 'allocated_bytes', 'device', 'inode', 'nlink', 'mtime_ns', 'ctime_ns')
ROOTS = ('/', '/root/autodl-tmp', '/dev/shm')
OPEN_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def emit(event, **details):
    print(json.dumps(dict(event=event, utc=utc(), manifest_sha256=MANIFEST_SHA, **details),
                     ensure_ascii=True, separators=(',', ':')), flush=True)


def message(limit=2_000_000, deadline=45):
    if not select.select([sys.stdin], [], [], deadline)[0]:
        raise TimeoutError('Control acknowledgement timed out')
    line = sys.stdin.readline(limit)
    require(line.endswith('\n'), 'Control channel closed or exceeded the limit')
    return json.loads(line)


def parse_plan(plan):
    data = base64.b64decode(plan['manifest_b64'], validate=True)
    require(hashlib.sha256(data).hexdigest() == MANIFEST_SHA, 'Unexpected whitelist bytes')
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))
    require(len(rows) == len({r['server_path'] for r in rows}) == 277, 'Unexpected whitelist count')
    require(len({(r['device'], r['inode']) for r in rows}) == len(rows), 'Duplicate inode')
    require(hashlib.sha256(json.dumps(plan['retained'],sort_keys=True).encode()).hexdigest()
            == RETAINED_SHA, 'Protected manifest changed')
    require(len(plan['retained']) == 167, 'Missing endpoint or old E050 protections')
    protected = {r['server_path'] for r in plan['retained']}
    require(len(protected) == 167 and protected.isdisjoint(r['server_path'] for r in rows),
            'Allowlist overlaps protected files')
    skips = plan.get('local_skips', {})
    require(set(skips) <= {r['server_path'] for r in rows}, 'Unexpected skip key')
    base = r'/root/p5h200_y26_seed42_20261210'
    scopes = {
        'complete':base+r'(?:_r3/formal/(?:j[01]|pcss)|_lambda12/formal/pcss)/checkpoints/E(?!000|200)\d{3}\.pt',
        'failed':base+r'(?:_r2)?/formal/j0/checkpoints/E(?!000)\d{3}\.pt',
        'smoke':base+r'(?:_r[23]|_lambda12)?/smoke/(?:j[01]|pcss)/checkpoints/E00[015]\.pt',
        'pch':base+r'(?:_r[23]|_lambda12)?/(?:(?:smoke|formal)/pcss|resume_probe)/runtime/tmp/torchinductor_root/precompiled_headers/[a-z0-9]{52}\.h\.gch',
        'e131_duplicate':base+r'_fu2756(?:fix)?/fixtures/j0/epoch_cache/000000_[a-f0-9]{32}/batch_0(?:[01]\d|20)\.packet',
    }
    require(Counter(x['source'] for x in rows)==dict(complete=154,failed=42,smoke=30,pch=9,e131_duplicate=42),
            'Allowlist categories changed')
    kept = {(r['device'],r['inode']) for r in plan['retained']}
    require(len(kept) == 167, 'Protected identities overlap')
    for row in rows:
        path = row['server_path']
        require(re.fullmatch(scopes[row['source']], path), 'Path escaped approved file category')
        if row['source'] in ('complete','failed'):
            epoch = int(path[-6:-3])
            require(epoch % 5 == 0 and 0 < epoch < 200, 'Not an intermediate checkpoint')
            require(not (('_r3/formal/j1/' in path and epoch==195) or ('_lambda12/' in path and epoch==150)), 'Best')
            if row['source']=='failed':
                require(epoch < (90 if '_r2/' in path else 130), 'Failure recovery point')
        pure = PurePosixPath(path)
        require(pure.is_absolute() and str(pure) == path and len(pure.parts) >= 4 and
                pure.parts[1] in ('tmp', 'root') and '..' not in pure.parts and
                not any(part.lower() in ('test', 'testing', '损伤训练数据集') or
                        part.lower().startswith('test_') for part in pure.parts), 'Invalid path in whitelist')
        require(re.fullmatch('[a-f0-9]{64}', row['sha256']) is not None, 'Invalid SHA256')
        for k in FIELDS:
            row[k] = int(row[k])
        require(row['nlink'] == 1 and row['mount'] == '/' and row['device'] == os.stat("/").st_dev
                and (row['device'], row['inode']) not in kept,
                'Unexpected approved links or volume')
    return rows, plan['retained'], skips


def parent_fd(path):
    directory, name = os.path.split(path)
    fd = os.open('/', OPEN_DIR)
    try:
        for part in PurePosixPath(directory).parts[1:]:
            next_fd = os.open(part, OPEN_DIR, dir_fd=fd)
            os.close(fd)
            fd = next_fd
    except BaseException:
        os.close(fd)
        raise
    return fd, name


def disk():
    volumes = {}
    for path in ROOTS:
        s = os.statvfs(path)
        volumes[path] = {
            'device': os.stat(path).st_dev, 'available_bytes': s.f_bavail * s.f_frsize,
            'free_bytes': s.f_bfree * s.f_frsize, 'total_bytes': s.f_blocks * s.f_frsize,
            'used_bytes': (s.f_blocks - s.f_bfree) * s.f_frsize, 'inodes': s.f_files,
            'free_inodes': s.f_ffree, 'fragment_bytes': s.f_frsize,
        }
    return volumes


def fd_id(s):
    return s.st_dev, s.st_ino


def file_id(s):
    return dict(zip(FIELDS, (s.st_size, s.st_blocks * 512, s.st_dev, s.st_ino,
                            s.st_nlink, s.st_mtime_ns, s.st_ctime_ns)))


def at_stat(parent, name, row):
    s = os.stat(name, dir_fd=parent, follow_symlinks=False)
    require(stat.S_ISREG(s.st_mode), 'File is not regular')
    actual = file_id(s)
    require(all(actual[k] == row[k] for k in FIELDS if k in row),
            'File identity, metadata or allocation changed')
    return actual


def hash_match(parent, name, row):
    original = at_stat(parent, name, row)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NOATIME | os.O_CLOEXEC
    with os.fdopen(os.open(name, flags, dir_fd=parent), 'rb') as f:
        require(file_id(os.fstat(f.fileno())) == original, 'File identity changed before hashing')
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
        require(file_id(os.fstat(f.fileno())) == original, 'File identity changed while hashing')
    require(at_stat(parent, name, row) == original and sha == row['sha256'], 'Server content differs')
    return dict(server_path=row['server_path'], sha256=sha, **original)


def stable_parent(parent, path):
    fresh, _ = parent_fd(path)
    try:
        require(fd_id(os.fstat(fresh)) == fd_id(os.fstat(parent)), 'Parent directory identity changed')
    finally:
        os.close(fresh)


def physical_extent_check(row):
    p = subprocess.run(['/usr/sbin/filefrag', '-v', row['server_path']],
                       capture_output=True, text=True, timeout=10)
    extents = re.findall(r'^\s*\d+:\s*.*$', p.stdout, re.M)
    require(p.returncode == 0 and not re.search(r'shared|delalloc|unknown|unwritten|inline', p.stdout, re.I) and
            len(extents) == int(row['extent_count']) and
            hashlib.sha256('\n'.join(extents).encode()).hexdigest()==row['extent_sha256'], 'Physical extents changed or cannot be verified')


def ancestry():
    own = {os.getpid()}
    pid = os.getppid()
    while pid and pid not in own:
        own.add(pid)
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError):
            break
    return own


def ssh_network_worker(p):
    # Only distinguish the observed OpenSSH privilege-separated, preauthentication
    # network process. User sessions and unclassified gaps retain the normal hold.
    try:
        role = (p / 'cmdline').read_bytes().partition(b'\x00')[0]
        if role not in (b'sshd: [net]', b'sshd: unknown [net]'):
            return None
        status = {line.partition(':')[0]:line.partition(':')[2].strip()
                  for line in (p / 'status').read_text().splitlines()}
        service = pwd.getpwnam('sshd').pw_uid
        if (status['Name'] != 'sshd' or service != 104 or status['Uid'].split() != ['104'] * 4 or
                int(status['CapEff'],16) or int(status['CapPrm'],16) or
                status['NoNewPrivs'] != '1' or status['Seccomp'] != '2'):
            return None
        parent = Path('/proc', status['PPid'])
        if (os.readlink(parent / 'exe') != '/usr/sbin/sshd' or
                {fd.name for fd in (p / 'fd').iterdir()} != {'0','1','2','3','4','5','8'}):
            return None
        root = {line.partition(':')[0]:line.partition(':')[2].strip()
                for line in (parent / 'status').read_text().splitlines()}
        if root['Uid'].split() != ['0'] * 4:
            return None
        return {'pid':p.name,'role':role.decode('ascii'),'uid':service,
                'root_monitor_pid':status['PPid'],'seccomp_mode':2}
    except (OSError, KeyError, ValueError):
        return None


def use_scan(row=None):
    candidate = row['server_path'] if row else None
    key = (row['device'], row['inode']) if row else None
    prefix = None
    if candidate:
        parts = PurePosixPath(candidate).parts
        stop = 4 if parts[1:3] == ('root', 'autodl-tmp') else 3
        prefix = str(PurePosixPath(*parts[:stop]))
    inode_key = (os.major(key[0]), os.minor(key[0]), key[1]) if key else None
    own = ancestry()
    result = dict(references=[], denied=[], denied_identity=[], verified_ssh_preauth=[], jobs=[], checked=0)
    jobs = ('torchrun', 'tools/pcss_phase2/run.py', 'tools/pcss_phase1/', 'tools/pcss_v04/continuation_run.py',
            'tools/pcss_phase3/', 'tools/pcss_phase4/', 'tools/pcss_phase5/',
            'tools.pcss_phase2.run', 'tools.pcss_phase3.run', 'tools.pcss_phase4.run',
            'tools.pcss_phase5.run', 'tools.pcss_phase6.run', 'train.py')
    for p in sorted(Path('/proc').iterdir()):
        if not p.name.isdecimal() or int(p.name) in own:
            continue
        result['checked'] += 1
        try:
            argv = (p / 'cmdline').read_bytes().decode('utf-8', errors='replace').split('\x00')
            for token in argv:
                if not token or len(token) > 512 or '\n' in token:
                    continue
                known_job = any(token.endswith(job) or (job.endswith('/') and job in token) for job in jobs)
                new_run = re.search(r'yolo[_-]?26|(?:^|[_/=-])c6(?:$|[_/-])|p5h200', token, re.I)
                if known_job or (new_run and (token.startswith(('/root/', '/usr/', 'tools.', '--'))
                                             or re.fullmatch(r'c6|yolo[_-]?26', token, re.I))):
                    result['jobs'].append({'pid': p.name, 'program': os.path.basename(token)})
                if candidate and (token == candidate or token.partition('=')[2] == candidate):
                    result['references'].append({'pid': p.name, 'kind': 'argv'})
            if not row:
                continue
            working_directory = os.readlink(p / 'cwd')
            if working_directory == prefix or working_directory.startswith(prefix + '/'):
                result['references'].append({'pid': p.name, 'kind': 'experiment_cwd'})
            for fd in (p / 'fd').iterdir():
                try:
                    if fd_id(fd.stat()) == key:
                        result['references'].append({'pid': p.name, 'kind': 'open_fd'})
                except (FileNotFoundError, ProcessLookupError):
                    continue
            with (p / 'maps').open() as mappings:
                for line in mappings:
                    parts = line.split(None, 5)
                    if len(parts) < 5 or parts[4] == '0':
                        continue
                    major, minor = (int(x, 16) for x in parts[3].split(':'))
                    mapped_name = parts[5].strip().removesuffix(' (deleted)') if len(parts) == 6 else ''
                    if (major, minor, int(parts[4])) == inode_key or mapped_name == candidate:
                        result['references'].append({'pid': p.name, 'kind': 'mmap'})
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            if p.exists():
                role = ssh_network_worker(p)
                if role:
                    result['verified_ssh_preauth'].append(role)
                    continue
                result['denied'].append(p.name)
                try:
                    info = (p / 'status').read_text()
                    pname = next(line for line in info.splitlines() if line.startswith('Name:')).split(':',1)[1].strip()
                    uid = next(line for line in info.splitlines() if line.startswith('Uid:')).split()[1]
                    result['denied_identity'].append({'pid':p.name,'name':pname,'real_uid':uid})
                except (OSError, StopIteration):
                    pass
    if inode_key:
        for line in Path('/proc/locks').read_text().splitlines():
            for tok in line.split():
                m = re.fullmatch(r'([0-9a-f]+):([0-9a-f]+):(\d+)', tok, re.I)
                if m and (int(m[1], 16), int(m[2], 16), int(m[3])) == inode_key:
                    result['references'].append({'kind': 'file_lock'})
    return result


def clear_uses(row=None):
    for _ in range(28):
        proof = use_scan(row)
        if not proof['denied'] or proof['references'] or proof['jobs']:
            break
        time.sleep(0.25)
        departed = [pid for pid in proof['denied'] if not Path('/proc',pid).exists()]
        if len(departed) == len(proof['denied']):
            # All identities missing from the process scan have since exited.
            proof['departed_after_initial_denial'] = departed
            proof['denied'] = []
            break
    require(not (proof['references'] or proof['jobs'] or proof['denied']),
            'Process use/dependency check did not clear: ' + json.dumps(proof))
    return proof


def gpu():
    p = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
                        '--format=csv,noheader'], text=True, capture_output=True, timeout=12)
    require(p.returncode == 0, 'Could not obtain GPU process inventory')
    return p.stdout.strip()


def protected_exact(rows):
    results = []
    for entry in rows:
        fd, name = parent_fd(entry['server_path'])
        try:
            results.append(hash_match(fd, name, entry))
        finally:
            os.close(fd)
    return results


def path_exists(row):
    parent, name = parent_fd(row['server_path'])
    try:
        found = os.stat(name, dir_fd=parent, follow_symlinks=False)
        return dict(present=True, identity=file_id(found), regular=stat.S_ISREG(found.st_mode))
    except FileNotFoundError:
        return dict(present=False)
    finally:
        os.close(parent)


def readonly(rows, protected):
    emit('readonly', paths={r['server_path']: path_exists(r) for r in rows},
         protected=protected_exact(protected), disk=disk(), gpu_compute=gpu(), usage=use_scan())


def extra_check(row, protected):
    path = row['server_path']
    if path.endswith('.pt'):
        receipt = Path(path).with_suffix('.receipt.json')
        require(receipt.resolve(strict=True) == receipt and hashlib.sha256(receipt.read_bytes()).hexdigest()
                == row['checkpoint_receipt_sha256'], 'Bound checkpoint receipt changed')
    if row['source']=='e131_duplicate':
        canonical = [x for x in protected if '_fu2756r2/' in x['server_path'] and
                     x['server_path'].endswith('/'+Path(path).name) and x['sha256']==row['sha256']]
        require(len(canonical)==1, 'No canonical E131')
        protected_exact(canonical)

def rehearse(rows, protected):
    require(not gpu(), 'Active GPU')
    before=protected_exact(protected)
    for row in rows:
        parent,name=parent_fd(row['server_path'])
        try:
            hash_match(parent,name,row)
            physical_extent_check(row)
            extra_check(row,protected)
            clear_uses(row)
            stable_parent(parent,row['server_path'])
        finally:
            os.close(parent)
    emit('dry_run',checked=len(rows),protected=len(before),disk=disk(),gpu=gpu())

def execute(rows, protected, skips):
    require(not gpu(), 'GPU compute is active')
    clearance = clear_uses()
    endpoints = protected_exact(protected)
    baseline = disk()
    nonce = secrets.token_hex(18)
    emit('ready', nonce=nonce, candidates=len(rows), disk_before=baseline, protected=endpoints, usage=clearance)
    require(message() == {'ack': 'ready', 'nonce': nonce, 'manifest_sha256': MANIFEST_SHA}, 'Ready ack mismatch')
    deleted = skipped = 0
    for number, row in enumerate(rows, 1):
        path = row['server_path']
        if path in skips:
            emit('skip', number=number, server_path=path, reason=skips[path], stage=('carry' if skips[path].startswith('Prior attempt:') else 'local_archive'))
            skipped += 1
            continue
        parent = None
        unlinked = False
        try:
            parent, name = parent_fd(path)
            observed = hash_match(parent, name, row)
            physical_extent_check(row)
            extra_check(row, protected)
            proof = clear_uses(row)
            emit('intent', number=number, nonce=nonce, original=observed, usage=proof)
            ack = message()
            token = dict(nonce=nonce, number=number, path=path)
            if ack == {'ack': 'skip', **token}:
                emit('skip', number=number, server_path=path, reason='Local archive read stamp changed.',
                     stage='local_archive_before_unlink')
                skipped += 1
                continue
            require(ack == {'ack': 'intent', **token}, 'Per-item ack mismatch')
            require(not gpu(), 'GPU compute became active before unlink')
            physical_extent_check(row)
            latest_use = clear_uses(row)
            stable_parent(parent, path)
            require(at_stat(parent, name, row) == {k: observed[k] for k in FIELDS},
                    'File changed between intent and unlink')
            os.unlink(name, dir_fd=parent)
            unlinked = True
            deleted += 1
            durable = True
            try:
                os.fsync(parent)
            except OSError:
                durable = False
            presence = path_exists(row)
            emit('deleted', number=number, original=observed, path_absent=not presence['present'],
                 directory_retained=True, parent_fsync=durable, usage_at_unlink=latest_use)
            require(durable and not presence['present'], 'Post-unlink directory or path inconsistency')
        except (OSError, ValueError, subprocess.TimeoutExpired) as err:
            if unlinked:
                raise
            emit('skip', number=number, server_path=path, reason=str(err), stage='server_file')
            skipped += 1
            if 'GPU' in str(err) or 'Process use/dependency' in str(err):
                raise
            if isinstance(err, (TimeoutError, BrokenPipeError)) or str(err) == 'Per-item ack mismatch':
                raise
        finally:
            if parent is not None:
                os.close(parent)
    emit('complete', deleted_count=deleted, skipped_count=skipped, disk_before=baseline,
         disk_after=disk(), gpu_compute=gpu(), protected=protected_exact(protected))


def main():
    try:
        plan = message(deadline=60)
        rows, protected, skips = parse_plan(plan)
        if plan['action'] == 'dry_run':
            rehearse(rows,protected)
        elif plan['action'] == 'read_only':
            readonly(rows, protected)
        else:
            require(plan['action'] == 'execute_r3_277', 'Invalid command mode')
            execute(rows, protected, skips)
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as err:
        emit('hold', reason=str(err))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
