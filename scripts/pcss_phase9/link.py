"""Pinned Windows transport and immutable source deployment. No remote repo changes."""
from pathlib import Path
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import time
from .policy import ROOT, TMP, PY, SOURCE, OUT, BRANCH, PIN, HOST, PLAN, safe_id, require, sha256, seal, private, read
from .resources import windows_space
from .operations import local_policy,local_root,OPS_PIN

def ssh():
    cfg=read(private()/'ledger/link.json')
    return ['ssh','-T','-o','BatchMode=yes','-o','ClearAllForwardings=yes','-o','ControlMaster=no',
            '-o','ControlPath=none','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
            '-o','HostKeyAlias='+cfg['pin'],'-o','ConnectTimeout=10','-o','ConnectionAttempts=1',
            '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',cfg['alias']]


def remote(command, data=b'', *, timeout=180):
    body='set -eu\numask 077\ntest "$(hostname | sha256sum | cut -d" " -f1)" = '+HOST+'\n'+command
    t=time.time()
    proc=subprocess.run(ssh()+['bash --noprofile --norc -c '+shlex.quote(body)], input=data,
                        capture_output=True,timeout=timeout)
    seal(private()/f'logs/link/{time.time_ns()}.json',dict(start=t,end=time.time(),rc=proc.returncode,
         command=hashlib.sha256(command.encode()).hexdigest(),sent=len(data),received=len(proc.stdout)))
    if proc.returncode:
        detail=proc.stderr.decode(errors='replace')
        if not detail:
            detail=f'SSH exited {proc.returncode}, partial stdout length {len(proc.stdout)}'
        raise RuntimeError(detail)
    return proc.stdout


def readback(path):
    require(path.is_relative_to(ROOT) and '..' not in path.parts,'remote path')
    return json.loads(remote('cat -- '+shlex.quote(str(path))))


def bundle():
    from tools.pcss_phase4.deploy import restore_replay_source_bytes, PRECISION
    def git(*args):
        return subprocess.check_output(['git','-c','core.autocrlf=false',*args],cwd=SOURCE)
    commit=git('rev-parse','HEAD').decode().strip()
    require(git('branch','--show-current').decode().strip()==BRANCH,'wrong branch')
    git('merge-base','--is-ancestor',PLAN['base'],commit)
    names=['tools','configs',PRECISION,'scripts/pcss_phase9','scripts/pcss_phase6/evaluation/replay.py',
           'scripts/pcss_phase6b/engine/evaluation.py','results/pcss_phase9/engineering/AMP_PROBE_001.json','results/pcss_phase9/NUMERIC.json','results/pcss_phase9/HISTORY.json','results/pcss_phase9/PROTOCOL.json']
    require(not git('status','--porcelain','--',*names),'undeployed changes')
    raw=git('archive','--format=tar.gz',commit,*names)
    data,_=restore_replay_source_bytes(raw)
    return commit,data


def upload(path, data, *, vectors=False):
    require(path.is_relative_to(TMP if vectors else ROOT) and '..' not in path.parts and
            all(c.isalnum() or c in '/_-.' for c in str(path)) and
            (not vectors or path.parent.name=='vectors' and path.parent.parent.parent==TMP
             and path.parent.parent.name.startswith('calibrate_') and path.suffix=='.pt'),'destination scope')
    label=shlex.quote(str(path))
    pin=hashlib.sha256(data).hexdigest()
    remote(f'''set -o noclobber
test "$(realpath -m {label})" = {label}
test ! -L {label}
mkdir -p {shlex.quote(str(path.parent))}
test "$(stat -c %d {path.parent})" = "$(stat -c %d {TMP.parent if vectors else ROOT.parent})"
if [ ! -e {label} ]; then
  incoming=$(mktemp {label}.part.XXXXXXXX)
  trap 'test ! -f "$incoming" || unlink -- "$incoming"' EXIT
  cat >| "$incoming"
  test "$(stat -c %s "$incoming")" = "{len(data)}"
  echo "{pin}  $incoming" | sha256sum --check --strict
  sync -f "$incoming"
  ln -T -- "$incoming" {label}
  unlink -- "$incoming"
  trap - EXIT
  sync -f {path.parent}
else
  cat > /dev/null
fi
test -f {label} && test ! -L {label} && test "$(stat -c %h {label})" = 1
echo "{pin}  "{label} | sha256sum --check --strict''',data,timeout=900)
    return pin


def deploy():
    commit,raw=bundle()
    base=ROOT/('src_'+commit[:12])
    start_pin=local_policy()
    windows_space(private(),len(raw))
    remote(f'''if [ ! -e {ROOT} ]; then mkdir -m700 {ROOT}; fi
test "$(realpath -e {ROOT})" = {ROOT}
test "$(stat -c %u:%a {ROOT})" = 0:700
test "$(stat -c %d {ROOT})" = "$(stat -c %d /root)"
test "$(df --output=avail -B1 /root | tail -1)" -gt {8*2**30+len(raw)*20+100000000}''')
    require(upload(ROOT/'START_V2.json',(local_root()/'START_V2.json').read_bytes())==start_pin,'policy deployment')
    sig=upload(base/'source.tar.gz',raw)
    for row in read(OUT/'HISTORY.json')['archives']:
        f=private()/'history'/str(row['seed'])/'reference.json'
        require(sha256(f)==row['reference_sha'],'changed reference')
        home=ROOT/'history'/str(row['seed'])
        upload(home/f.name,f.read_bytes())
        upload(home/'train.json',json.dumps(dict(inputs=read(f)['inputs']),sort_keys=True).encode())
    command=f'''cd {base}
test ! -e code
mkdir code
tar -xzf source.tar.gz -C code
cd code
find tools scripts configs results -type f -print0 | sort -z | xargs -0 sha256sum > ../SOURCES
sha256sum ../SOURCES'''
    source_pin=remote(command).decode().split()[0]
    marker=dict(commit=commit,protocol=PIN,operations=OPS_PIN,start=start_pin,package=sig,files=source_pin,bytes=len(raw))
    upload(base/'DEPLOYED.json',json.dumps(marker,sort_keys=True).encode())
    require(readback(base/'DEPLOYED.json')==marker,'remote publish')
    seal(private()/f'ledger/deploy_{commit[:12]}.json',marker)
    print(json.dumps(marker))


if __name__=='__main__':
    deploy()
