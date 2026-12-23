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
from .policy import ROOT, PY, SOURCE, OUT, BRANCH, PIN, HOST, PLAN, safe_id, require, sha256, seal, private, read
from .resources import windows_space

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
        raise RuntimeError((proc.stderr+proc.stdout[-500:]).decode(errors='replace'))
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
           'scripts/pcss_phase6b/engine/evaluation.py','results/pcss_phase9/NUMERIC.json','results/pcss_phase9/HISTORY.json','results/pcss_phase9/PROTOCOL.json']
    require(not git('status','--porcelain','--',*names),'undeployed changes')
    raw=git('archive','--format=tar.gz',commit,*names)
    data,_=restore_replay_source_bytes(raw)
    return commit,data


def upload(path, data):
    require(path.is_relative_to(ROOT) and '..' not in path.parts,'destination scope')
    label=shlex.quote(str(path))
    pin=hashlib.sha256(data).hexdigest()
    remote(f'''set -o noclobber
test "$(realpath -m {label})" = {label}
mkdir -p {shlex.quote(str(path.parent))}
if [ ! -e {label} ]; then
  cat > {label}
else
  cat > /dev/null
fi
test -f {label} && test ! -L {label}
echo "{pin}  "{label} | sha256sum --check --strict''',data,timeout=900)
    return pin


def deploy():
    commit,raw=bundle()
    base=ROOT/('src_'+commit[:12])
    start=read(private()/'ledger/START.json')
    require(start['base']==PLAN['base'] and start['host_hash']==HOST,'authorization identity')
    require(time.time()+1800<start['cut_unix'],'paid time reserve')
    windows_space(private(),len(raw))
    remote(f'''if [ ! -e {ROOT} ]; then mkdir -m700 {ROOT}; fi
test "$(realpath -e {ROOT})" = {ROOT}
test "$(stat -c %u:%a {ROOT})" = 0:700
test "$(stat -c %d {ROOT})" = "$(stat -c %d /root)"
test "$(df --output=avail -B1 /root | tail -1)" -gt {8*2**30+len(raw)*20+100000000}''')
    upload(ROOT/'START.json',json.dumps({k:start[k] for k in ('start_unix','cut_unix','host_hash','base')},sort_keys=True).encode())
    sig=upload(base/'source.tar.gz',raw)
    for row in read(OUT/'HISTORY.json')['archives']:
        f=private()/'history'/str(row['seed'])/'reference.json'
        require(sha256(f)==row['reference_sha'],'changed reference')
        upload(ROOT/'history'/str(row['seed'])/f.name,f.read_bytes())
    command=f'''cd {base}
test ! -e code
mkdir code
tar -xzf source.tar.gz -C code
cd code
find tools scripts configs results -type f -print0 | sort -z | xargs -0 sha256sum > ../SOURCES
sha256sum ../SOURCES'''
    source_pin=remote(command).decode().split()[0]
    marker=dict(commit=commit,protocol=PIN,package=sig,files=source_pin,bytes=len(raw))
    upload(base/'DEPLOYED.json',json.dumps(marker,sort_keys=True).encode())
    require(readback(base/'DEPLOYED.json')==marker,'remote publish')
    seal(private()/f'ledger/deploy_{commit[:12]}.json',marker)
    print(json.dumps(marker))


if __name__=='__main__':
    deploy()
