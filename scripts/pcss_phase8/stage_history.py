"""Restore only named, sealed checkpoint copies into new P8 data-disk files."""
import hashlib
import json
import os
from pathlib import Path
import tarfile
from scripts.pcss_phase6b.remote import remote,run
from tools.exp18.common import require,sha256

DEST='/root/autodl-tmp/p8_20261218'
LOCAL=Path(os.environ['P8_ARCH'])/'restore'
P7=Path(os.environ['P7_ARCH'])
PINS=json.loads(Path('configs/pcss_phase8/history.json').read_bytes())


def stage(t,epoch):
    key=f'checkpoints/E{epoch:03d}.receipt.json'
    side=P7/t/'input01'/key
    require(sha256(side)==PINS[t][key],'pinned historical receipt')
    meta=json.loads(side.read_bytes())
    name=f'E{epoch:03d}.pt'
    require(meta['file']=='checkpoints/'+name and meta['epoch']==epoch,'checkpoint path')
    p=LOCAL/t/name
    if not p.exists():
        path=P7/'_packages'/(t.lower()+'-formal01')/'ARM.tar.gz'
        pin=json.loads(Path('results/pcss_phase8/g0/H1.json').read_bytes())[t]['archive']
        require(sha256(path)==pin,'H1')
        with tarfile.open(path,'r:gz') as tar:
            for i in tar:
                if i.name.endswith('/checkpoints/'+name):
                    raw=tar.extractfile(i).read()
                    require(hashlib.sha256(raw).hexdigest()==meta['sha256'],'restored member')
                    with p.open('xb') as f:
                        f.write(raw)
                    break
    require(sha256(p)==meta['sha256'] and p.stat().st_size==meta['bytes'],'archive CPU restore')
    folder=DEST+'/restore/'+t
    full=folder+'/'+name
    verify=f"test -f {full}; test ! -L {full}; echo '{meta['sha256']}  {full}' | sha256sum --quiet -c -"
    status=run(f"""test $(realpath -e /root/autodl-tmp) = /root/autodl-tmp
for d in {DEST} {DEST}/restore {folder}; do
 if ! test -e "$d"; then mkdir -m 700 "$d"; fi
 test "$(realpath -e "$d")" = "$d"
done
if test -e {full}; then {verify}; echo PRESENT; else echo STAGE; fi
""").strip()
    if status==b'STAGE':
        remote(f"""set -euC; umask 077
test $(df -B1 --output=avail {DEST} | tail -1) -gt {meta['bytes']+int(1.55*2**30)}
test $(df --output=iavail {DEST} | tail -1) -gt 104096
test $(realpath -e {folder}) = {folder}
part=$(mktemp -d {folder}/incoming.XXXXXXXX)
cat > "$part"/data
echo '{meta['sha256']}  '"$part"/data | sha256sum --quiet -c -
ln "$part"/data {full}
unlink "$part"/data
rmdir "$part"
{verify}""",p.read_bytes())
    else:
        require(status==b'PRESENT','receipt')
    print(t,epoch,meta['sha256'],flush=True)


if __name__=='__main__':
    for t,e in [('B02',100),('R01',100),('F01',20)]:
        stage(t,e)
