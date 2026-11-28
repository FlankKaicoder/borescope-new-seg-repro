"""Install the pinned EXP18 Git checkout on AutoDL from a SHA-bound bundle on stdin."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


MOUNT = Path('/root/autodl-tmp')
HISTORICAL = MOUNT / 'borescope-new-seg-repro'
HISTORICAL_REPOS = (HISTORICAL, MOUNT / 'borescope-exp17-j2', Path('/root/borescope-exp17-j2-r5'))
CHECKOUT = MOUNT / 'borescope-exp18-3080ti-gate'
OUTPUT_ROOT = MOUNT / 'exp18_gpu_engineering_v2'
BRANCH = 'codex/exp18-3080ti-gate'
BASE = '3d8d938a052b096fafa18c93934355feab673cc7'
CODE = 'a28201be141bc2f19c1011c84f96e6908454904c'
V2 = '7b72c2570e2b7d04e927d69b31d40be444341d5e'
DRAFT = 'configs/exp18/amp_3080ti_draft.json'
SPARSE_PATHS = (
    '/*.md', '/.gitattributes', '/.gitignore', '/configs/', '/docs/', '/tools/', '/scripts/',
    '/results/exp17_j2_repaired_seed42/protocol_candidate_v5.json',
    '/results/exp18_cpu/', '/results/exp18_gpu/3080ti_engineering/',
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args, *, cwd=None):
    return subprocess.check_output(args, cwd=cwd, timeout=100, text=True, encoding='utf-8').strip()


def git(repo, *args):
    return run(['git', '--no-optional-locks', '-c', 'core.hooksPath=/dev/null', '-c', 'gc.auto=0',
                '-C', str(repo), *args])


def project(path):
    number, flags, _ = run(['lsattr', '-p', '-d', str(path)]).split(maxsplit=2)
    require('P' in flags and number.isdecimal(), 'XFS project inheritance is missing')
    return int(number)


def quota(path):
    stat = os.statvfs(path)
    return {'free_bytes': stat.f_bavail * stat.f_frsize, 'free_inodes': stat.f_favail,
            'total_bytes': stat.f_blocks * stat.f_frsize, 'total_inodes': stat.f_files}


def write_new(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    require(sys.platform == 'linux' and len(sys.argv) == 5, 'Expected Linux, bundle length, two SHAs and probe run ID')
    expected_length, bundle_sha, code_sha, probe_id = sys.argv[1:]
    require(all(re.fullmatch(r'[0-9a-f]{64}', sha) for sha in (bundle_sha, code_sha)), 'Invalid SHA-256')
    require(re.fullmatch(r'\d{8}T\d{6}Z_[0-9a-f]{8}', probe_id), 'Invalid probe run ID')
    length = int(expected_length)
    require(0 < length <= 8 * 1024**2, 'Unexpected bundle length')
    raw = sys.stdin.buffer.read(length + 1)
    require(len(raw) == length and hashlib.sha256(raw).hexdigest() == bundle_sha, 'Bundle transfer differs')

    require(MOUNT.resolve(strict=True) == MOUNT, 'Unsafe mount path')
    fields = run(['findmnt', '-n', '-o', 'TARGET,FSTYPE,OPTIONS', '-T', str(MOUNT)]).split()
    require(fields[:2] == [str(MOUNT), 'xfs'] and 'prjquota' in fields[2].split(','), 'Expected mount changed')
    probe = MOUNT / ('exp18_linux_probe_' + probe_id)
    require(probe.resolve(strict=True) == probe and probe.is_dir(), 'Unsafe probe location')
    probe_receipt = probe / 'LINUX_STORAGE_PROBE.json'
    probe_raw = probe_receipt.read_bytes()
    probe_row = json.loads(probe_raw)
    project_id, device = project(MOUNT), MOUNT.stat().st_dev
    require(probe_row['status'] == 'LINUX_STORAGE_PROBE_PASS' and probe_row['output_mount'] == str(MOUNT)
            and project(probe) == project_id and probe.stat().st_dev == device, 'Linux probe does not bind the mount')
    before = quota(MOUNT)
    require(before['free_bytes'] > (32 * 1024**3 + 64 * 1024**2) and before['free_inodes'] > 8192,
            'Insufficient headroom for sparse checkout')
    require(not any(os.path.lexists(p) for p in (CHECKOUT, OUTPUT_ROOT)), 'An EXP18 destination already exists')
    heads = {str(p): git(p, 'rev-parse', 'HEAD') for p in HISTORICAL_REPOS}
    common = Path(git(HISTORICAL, 'rev-parse', '--path-format=absolute', '--git-common-dir'))
    require(common == HISTORICAL / '.git' and common.resolve(strict=True) == common, 'Unsafe historical object store')
    require(git(HISTORICAL, 'cat-file', '-t', BASE) == 'commit', 'Shared bundle base is missing')

    CHECKOUT.mkdir(mode=0o700)
    git(CHECKOUT, 'init', '--initial-branch=exp18-deploy-bootstrap')
    git_data = CHECKOUT / '.git'
    alternate = common / 'objects'
    write_new(git_data / 'objects/info/alternates', (str(alternate) + '\n').encode())
    git(CHECKOUT, 'update-ref', 'refs/exp18-deploy/shared-base', BASE)
    bundle = git_data / 'exp18-3080ti-gate.bundle'
    write_new(bundle, raw)
    ref = 'refs/heads/' + BRANCH
    require(git(CHECKOUT, 'bundle', 'list-heads', str(bundle)) == f'{CODE} {ref}', 'Bundle ref does not match pinned code')
    git(CHECKOUT, 'bundle', 'verify', str(bundle))
    git(CHECKOUT, 'fetch', '--no-tags', str(bundle), f'{ref}:{ref}')
    git(CHECKOUT, 'merge-base', '--is-ancestor', V2, CODE)

    git(CHECKOUT, 'config', '--local', 'core.sparseCheckout', 'true')
    git(CHECKOUT, 'config', '--local', 'core.sparseCheckoutCone', 'false')
    write_new(git_data / 'info/sparse-checkout', ('\n'.join(SPARSE_PATHS) + '\n').encode())
    git(CHECKOUT, 'checkout', BRANCH)
    require(git(CHECKOUT, 'rev-parse', 'HEAD') == CODE and git(CHECKOUT, 'branch', '--show-current') == BRANCH,
            'Installed checkout identity differs')
    paths = git(CHECKOUT, 'ls-files', '-t', '-z').split('\0')
    installed = [entry[2:] for entry in paths if entry.startswith('H ')]
    require(len(installed) < 2048 and not (CHECKOUT / 'datasets').exists(), 'Sparse checkout scope widened')
    observed = json.loads(run([sys.executable, '-B', '-s', '-m', 'tools.exp18.engineering3080', 'describe'], cwd=CHECKOUT))
    draft = json.loads((CHECKOUT / DRAFT).read_bytes())
    require(observed == draft and len(observed['cases']) == 7 and observed['lambda_state'] is None
            and observed['formal_training_authorized'] is False, 'Sealed description differs after checkout')
    require(not git(CHECKOUT, 'status', '--porcelain', '--untracked-files=all'), 'Checkout is dirty')
    require(heads == {str(p): git(p, 'rev-parse', 'HEAD') for p in HISTORICAL_REPOS}, 'Historical HEAD changed')

    OUTPUT_ROOT.mkdir(mode=0o700)
    require(all(p.stat().st_dev == device and project(p) == project_id for p in (CHECKOUT, OUTPUT_ROOT)),
            'Checkout or output root left the project')
    post = quota(OUTPUT_ROOT)
    receipt = {
        'status': 'CHECKOUT_PASS', 'checkout': str(CHECKOUT), 'branch': BRANCH, 'code_commit': CODE,
        'shared_base': BASE, 'storage_v2_base': V2, 'read_only_git_objects': str(alternate), 'git_clean': True,
        'historical_heads': heads, 'sparse_patterns': SPARSE_PATHS, 'tracked_paths_materialized': len(installed),
        'host': os.uname().nodename, 'kernel': os.uname().release, 'deployment_source_sha256': code_sha,
        'bundle_path': str(bundle), 'bundle_sha256': bundle_sha, 'bundle_bytes': length,
        'output_mount': str(MOUNT), 'output_root': str(OUTPUT_ROOT), 'project_id': project_id,
        'device': f'{os.major(device)}:{os.minor(device)}', 'mount_before': before, 'output_root_after': post,
        'linux_probe_path': str(probe_receipt), 'linux_probe_sha256': hashlib.sha256(probe_raw).hexdigest(),
        'amp_profile_sha256': observed['profile_sha256'], 'fixed_cases': [case['step'] for case in observed['cases']],
        'lambda_state': None, 'formal_training_authorized': False,
    }
    result = (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode()
    write_new(git_data / 'EXP18_CHECKOUT_RECEIPT.json', result)
    sys.stdout.buffer.write(result)


if __name__ == '__main__':
    main()
