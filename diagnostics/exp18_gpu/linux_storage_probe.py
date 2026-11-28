"""Probe a new, isolated AutoDL XFS directory with synthetic bytes only."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys


MOUNT = Path('/root/autodl-tmp')
DISK_FLOOR = 32 * 1024**3
PROBE_CAP = 8 * 1024**2
CHILD = '''
import fcntl, os, signal, sys
from pathlib import Path
root = Path(sys.argv[1])
step = sys.argv[2]
with (root / 'lease.lock').open('rb') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (root / (step + '.partial')).open('xb') as stream:
        stream.write(b'isolated synthetic failed write' * 64)
        stream.flush()
        os.fsync(stream.fileno())
    if step == 'uncommitted':
        os.rename(root / (step + '.partial'), root / (step + '.bin'))
    d = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)
    print('ready', flush=True)
    signal.pause()
'''


def require(result, message):
    if not result:
        raise RuntimeError(message)


def flush_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_new(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def read_json(path):
    return json.loads(path.read_bytes())


def capacity(path):
    vfs = os.statvfs(path)
    return {'total_bytes': vfs.f_blocks * vfs.f_frsize,
            'free_bytes': vfs.f_bavail * vfs.f_frsize,
            'free_inodes': vfs.f_favail, 'total_inodes': vfs.f_files}


def attributes(path):
    result = subprocess.check_output(['lsattr', '-p', '-d', str(path)], text=True, timeout=8)
    project, flags, _ = result.split(maxsplit=2)
    require(project.isdecimal() and 'P' in flags, 'XFS project inheritance is missing')
    return {'project_id': int(project), 'flags': flags}


def publish(root, step):
    name = f'gen_{step}.bin'
    raw = f'synthetic generation {step}\n'.encode() * 1024
    partial, destination = root / f'gen_{step}.partial', root / name
    save_new(partial, raw)
    require(not os.path.lexists(destination), 'Destination unexpectedly exists')
    os.rename(partial, destination)
    flush_dir(root)
    row = {'step': step, 'slot': step % 2, 'name': name, 'sha256': hashlib.sha256(raw).hexdigest()}
    journal = root / 'commits.jsonl'
    with journal.open('ab') as stream:
        stream.write((json.dumps(row, sort_keys=True) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())
    return row


def retained(root):
    generations = {}
    for line in (root / 'commits.jsonl').read_bytes().splitlines(keepends=True):
        require(line.endswith(b'\n'), 'Torn synthetic journal')
        row = json.loads(line)
        generations[row['slot']] = row
    for row in generations.values():
        value = hashlib.sha256((root / row['name']).read_bytes()).hexdigest()
        require(value == row['sha256'], 'Committed synthetic payload changed')
    return list(generations.values())


def failure(root, mode, expected):
    child = subprocess.Popen([sys.executable, '-I', '-B', '-S', '-c', CHILD, str(root), mode],
                             stdout=subprocess.PIPE)
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            require(selector.select(10) and child.stdout.readline() == b'ready\n', 'Child did not reach fault point')
        with (root / 'lease.lock').open('rb') as contender:
            try:
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise RuntimeError('A second process acquired an occupied lease')
    finally:
        child.kill()
        code = child.wait(timeout=10)
        child.stdout.close()
    require(code == -signal.SIGKILL, 'Fault injection ended without SIGKILL')
    with (root / 'lease.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        closure = retained(root)
    require(closure == expected, 'Fault changed the committed rolling slots')
    artifact = mode + ('.partial' if mode == 'before_rename' else '.bin')
    require((root / artifact).is_file(), 'Fault did not leave the expected artifact')
    return {'fault': mode, 'exit': code, 'second_writer_blocked': True,
            'lease_reacquired': True, 'committed_slots_unchanged': True, 'uncommitted_artifact': artifact}


def main():
    require(sys.platform == 'linux' and len(sys.argv) == 3, 'Expected Linux, a run ID and the script SHA')
    run_id, script_sha = sys.argv[1:]
    require(re.fullmatch(r'\d{8}T\d{6}Z_[0-9a-f]{8}', run_id), 'Unsafe probe run ID')
    require(re.fullmatch(r'[0-9a-f]{64}', script_sha), 'Invalid script SHA')
    require(MOUNT.resolve(strict=True) == MOUNT, 'Unsafe mount path')
    mount = subprocess.check_output(['findmnt', '-n', '-o', 'TARGET,FSTYPE,OPTIONS', '-T', str(MOUNT)],
                                    text=True, timeout=8).split()
    require(mount[:2] == [str(MOUNT), 'xfs'] and 'prjquota' in mount[2].split(','),
            'Expected XFS project enforcement')
    root_attrs, before = attributes(MOUNT), capacity(MOUNT)
    require(before['free_bytes'] > DISK_FLOOR + PROBE_CAP, 'Storage headroom is below the engineering floor')
    root = MOUNT / ('exp18_linux_probe_' + run_id)
    root.mkdir(mode=0o700)
    flush_dir(MOUNT)
    dev = MOUNT.stat().st_dev
    child_attrs = attributes(root)
    require(root.stat().st_dev == dev and child_attrs['project_id'] == root_attrs['project_id'],
            'Probe left the audited XFS project')
    require(capacity(root)['total_bytes'] == before['total_bytes'], 'Project statvfs differs in the child')

    save_new(root / 'lease.lock', b'EXP18 isolated synthetic lease\n')
    save_new(root / 'commits.jsonl', b'')
    flush_dir(root)
    first, second = publish(root, 0), publish(root, 1)
    require(retained(root) == [first, second], 'Initial synthetic commits are missing')
    faults = [failure(root, mode, [first, second]) for mode in ('before_rename', 'uncommitted')]
    third = publish(root, 2)
    require(retained(root) == [third, second], 'Rotation did not preserve the latest two committed slots')
    artifacts = {p.name: {'bytes': p.stat().st_size, 'allocated_bytes': p.stat().st_blocks * 512,
                          'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(root.iterdir())}
    written = sum(row['allocated_bytes'] for row in artifacts.values())
    require(written < PROBE_CAP, 'Synthetic fixture exceeded its cap')
    receipt = {'status': 'LINUX_STORAGE_PROBE_PASS', 'output_mount': str(MOUNT), 'probe_directory': str(root),
               'probe_source_sha256': script_sha, 'host': os.uname().nodename, 'kernel': os.uname().release,
               'device': f'{os.major(dev)}:{os.minor(dev)}', 'root_project': root_attrs, 'probe_project': child_attrs,
               'mount_before': before, 'probe_after': capacity(root), 'storage_cap_bytes': PROBE_CAP,
               'allocated_artifact_bytes_before_receipt': written, 'file_and_directory_fsync': True,
               'atomic_new_file_rename': True, 'faults': faults, 'retained': [third, second],
               'artifacts': artifacts}
    raw = (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode()
    save_new(root / 'LINUX_STORAGE_PROBE.json', raw)
    flush_dir(root)
    require(read_json(root / 'LINUX_STORAGE_PROBE.json') == receipt, 'Receipt reread failed')
    sys.stdout.buffer.write(raw)


if __name__ == '__main__':
    main()
