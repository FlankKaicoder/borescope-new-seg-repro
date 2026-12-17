"""Publish only tracked P8 code to a new immutable directory on the pinned host."""
import hashlib
import io
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from scripts.pcss_phase6b.remote import remote,run

ROOT='/root/p8_20261218'
P7='/root/p7_20261215/src_r0101'
P5='/root/p5h200_y26_seed42_20261210_r3/source'
PY='/root/p5env_y26_seed42_20261210/.venv/bin/python'
PIN='dff92c5b13f276b1c1992df3477d92665069bc79edf5265b4f1b0be0472586f7'

def environment(tag):
    if not re.fullmatch('src_[a-z0-9_]+',tag):
        raise ValueError(tag)
    return f"""set -euo pipefail
umask 077
cd {P7}
echo '{PIN}  SOURCE.SHA256' | sha256sum -c --quiet -
sha256sum --quiet -c SOURCE.SHA256
cd {ROOT}/{tag}
sha256sum --quiet -c SOURCE.SHA256
export PYTHONPATH={ROOT}/{tag}:{P7}:{P5} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false NO_ALBUMENTATIONS_UPDATE=1
"""

def publish(tag):
    env=environment(tag)
    files=subprocess.check_output(['git','ls-files','scripts/pcss_phase8','configs/pcss_phase8']).decode().splitlines()
    head=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
    buf=io.BytesIO()
    pins=[]
    with tarfile.open(mode='w:gz',fileobj=buf) as tar:
        for name in [*files,'COMMIT','SOURCE.SHA256']:
            if name=='SOURCE.SHA256':
                body=''.join(pins).encode()
            elif name=='COMMIT':
                body=(head+'\n').encode()
            else:
                if not re.fullmatch(r'(scripts|configs)/pcss_phase8/(?:\w+|arms/(?:A0[1-4]|[BC]0[12]))\.(py|json)',name):
                    raise ValueError(name)
                body=subprocess.check_output(['git','show','HEAD:'+name])
                if Path(name).read_bytes()!=body:
                    raise ValueError('uncommitted source')
                if name.endswith('.py'):
                    compile(body,name,'exec')
            pins.append(hashlib.sha256(body).hexdigest()+'  '+name+'\n')
            info=tarfile.TarInfo(name)
            info.mode=0o600
            info.size=len(body)
            tar.addfile(info,io.BytesIO(body))
    data=buf.getvalue()
    dest=ROOT+'/'+tag
    pin=hashlib.sha256(data).hexdigest()
    remote(f"set -eu; umask 077; test $(realpath -e {ROOT}) = {ROOT}; mkdir {dest}; cd {dest}; "
           f"cat >release.tgz; echo '{pin}  release.tgz' | sha256sum --quiet -c -; tar -xzf release.tgz",data)
    run(env)
    print(tag,head,pin)

if __name__=='__main__':
    publish(sys.argv[1])
