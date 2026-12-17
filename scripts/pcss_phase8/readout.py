"""Deterministic probe roster for K1..K5. The roster never feeds the initialization or training."""
import hashlib
import json
import os
from pathlib import Path
import tarfile
from tools.exp18.common import require,sha256,digest
from .policy import ROOT,ARMS,arm_id,GIB,SOURCE
from .probe import STATES

STAGING=Path('/dev/shm/p8_20261218_probes')
PIN='READOUT.json'


def selected(available,decision):
    wanted=set()
    for a,b in [('P8-A01','P7-B02'),('P8-A02','P7-R01'),('P8-A03','P7-F01'),('P8-A04','P7-F03')]:
        if a in available:
            n=ARMS[a[3:]]['epochs']
            points={n,available[a],available[b]}
            if n==200:
                points.add(100)
            wanted.update((x,e) for e in points for x in (a,b))
    for num,prior in [('01','P7-B02'),('02','P7-R01')]:
        j=prior if decision=='DINO' else 'P8-A'+num
        arms=[v for v in ('P8-B'+num,'P8-C'+num) if v in available]
        if arms:
            require(decision in ('DINO','COCO') and j in available,'matched J0')
            arms.append(j)
            points={100,200,*[available[t] for t in arms]}
            wanted.update((t,e) for e in points for t in arms)
    wanted-={('P7-'+s['task'],s['epoch']) for s in STATES}
    require(0<len(wanted)<=44,'total probe states')
    return sorted(wanted)


def stage():
    from .decision import read,OUT
    from .paired import BASE,directory,summarize
    from .evaluate import save
    from .cache import budget
    from scripts.pcss_phase6b.remote import run,remote
    p7=Path(os.environ['P7_ARCH'])
    available={'P7-'+t:summarize(directory('P7-'+t)/'aps.csv')['best_epoch'] for t in ('B02','R01','F01','F03')}
    for t in ARMS:
        if (OUT/t/'formal/REPLAY.json').is_file():
            available['P8-'+t]=summarize(directory('P8-'+t)/'aps.csv')['best_epoch']
    selection=OUT/'INITIALIZATION_DECISION.json'
    decision=read(selection)['selected'] if selection.exists() else None
    wanted=selected(available,decision)
    budget(BASE,2*GIB)
    path=STAGING.as_posix()
    run(f"""test "$(realpath -e /dev/shm)" = /dev/shm
if ! test -e {path}; then mkdir -m 700 {path}; fi
test "$(realpath -e {path})" = {path}
test $(df -B1 --output=avail /dev/shm | tail -1) -gt {6*GIB}
test $(df --output=iavail /dev/shm | tail -1) -gt 104096""")
    records=[]
    for name,e in wanted:
        era,t=name.split('-')
        key=f'checkpoints/E{e:03}.pt'
        if era=='P7':
            doc=p7/t/'input01'/key.replace('.pt','.receipt.json')
            require(sha256(doc)==read(SOURCE/'configs/pcss_phase8/history.json')[t][key.replace('.pt','.receipt.json')],
                    'P7 receipt')
            seed=read(p7/t/'input01/START.json')['seed']
            src=BASE/'restore'/t/Path(key).name
            if not src.is_file():
                pkg=p7/'_packages'/(t.lower()+'-formal01')/'ARM.tar.gz'
                require(sha256(pkg)==read(OUT/'g0/H1.json')[t]['archive'],'historical archive')
                with tarfile.open(pkg,'r:gz') as tar:
                    entry,=[x for x in tar if x.name.endswith('/'+key)]
                    require(entry.isfile() and entry.size<65*2**20,'P7 entry')
                    payload=tar.extractfile(entry).read()
            else:
                payload=src.read_bytes()
        else:
            proof=read(OUT/t/'formal/ARCHIVE.json')
            pkg=BASE/'packages'/proof['job']
            arm=pkg/'restored'/arm_id(t)
            doc=arm/key.replace('.pt','.receipt.json')
            seed=ARMS[t]['seed']
            require(sha256(pkg/'MANIFEST.json')==proof['inventory'] and read(pkg/'VERIFIED.json')==proof and
                    sha256(doc)==read(pkg/'MANIFEST.json')[arm_id(t)+'/'+key.replace('.pt','.receipt.json')][0],
                    'P8 readout binding')
            payload=(arm/key).read_bytes()
        side=read(doc)
        pin=side['sha256']
        require(hashlib.sha256(payload).hexdigest()==pin and side['epoch']==e and
                side['bytes']==len(payload)<65*2**20,'PT identity')
        target=path+'/'+pin+'.pt'
        remote(f"""set -euC; umask 077
test $(df -B1 --output=avail /dev/shm | tail -1) -gt {3*GIB}
test "$(realpath -e {path})" = {path}
if ! test -e {target}; then cat > {target}; else cat >/dev/null; fi
test "$(realpath -e {target})" = {target}
echo '{pin}  {target}' | sha256sum -c --quiet -""",payload)
        records.append(dict(task=name,epoch=e,seed=seed,sha256=pin,payload=side['payload_state_sha256'],
                            master=side['role_state_sha256']['MASTER'],temporary=True))
        print('READOUT_VERIFIED',name,e,flush=True)
    dest=BASE/PIN
    save(dest,dict(available=available,decision=decision,records=records))
    remote(f"""set -euC; umask 077
cd {ROOT.as_posix()}
if ! test -e {PIN}; then cat > {PIN}; fi
echo '{sha256(dest)}  {PIN}' | sha256sum --quiet -c -""",dest.read_bytes())
    print('ROSTER',sha256(dest),len(records))


def inventory():
    from .probe import LEGACY,PROBE_PIN
    from .supervise import read,require_pass
    import subprocess
    require(sha256(LEGACY/'SOURCE.SHA256')==PROBE_PIN,'probe code')
    subprocess.run(['sha256sum','--quiet','-c','SOURCE.SHA256'],cwd=LEGACY,check=True)
    doc=read(ROOT/PIN)
    records=doc['records']
    require([(r['task'],r['epoch']) for r in records]==selected(doc['available'],doc['decision']),'roster')
    if doc['decision']:
        require(doc['decision']==read(ROOT/'INITIALIZATION_DECISION.json')['selected'],'J0')
    require(len({r['master'] for r in STATES+records})==len(STATES)+len(records),'unique models')
    for r in records:
        path=STAGING/(r['sha256']+'.pt')
        require(path.parent==STAGING and path.resolve(strict=True)==path and sha256(path)==r['sha256'],'staged PT')
        if r['task'].startswith('P8-'):
            require_pass(r['task'][3:],'formal')
    return dict(roster=sha256(ROOT/PIN),count=len(records))


if __name__=='__main__':
    stage()
