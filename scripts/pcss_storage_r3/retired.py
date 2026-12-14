"""Use the exact Phase 5 runner with an independent cache-only seal and live retirement checks."""
import control_exact_cleanup as controller
from pathlib import Path
from governance import *
import base64
import shlex
import zlib

MANIFEST='b84f5e3bfed13334d895f1d0fd19f780446e5ce229ef45d90807c12297291fdd'
PREFLIGHT='235cb8c383f5ffe14cd287d23fdbcf31147aa8c364e86454c600d7c482f889a5'
R=controller.AUDIT
DEST=R/'cache-cleanup'
original=controller.REMOTE
REMOTE=r"""
MANIFEST_SHA='b84f5e3bfed13334d895f1d0fd19f780446e5ce229ef45d90807c12297291fdd'

def parse_plan(plan):
    data=base64.b64decode(plan['manifest_b64'],validate=True)
    require(hashlib.sha256(data).hexdigest()==MANIFEST_SHA,'Cache roster seal')
    rows=list(csv.DictReader(io.StringIO(data.decode('utf-8'),newline='')))
    kept=plan['retained']
    require(hashlib.sha256(json.dumps(kept,sort_keys=True).encode()).hexdigest()==RETAINED_SHA,'Protection seal')
    protected={(x['device'],x['inode']) for x in kept}
    require(len(rows)==len({x['server_path'] for x in rows})==len({x['inode'] for x in rows})==2861,'Cache count')
    require(Counter(x['source'] for x in rows)=={'phase_2_train_cache':1006,'phase_3_train_cache':201,
            'phase_4_train_cache':804,'phase_5_train_cache':850},'Cache category')
    for row in rows:
        p=row['server_path']
        require(pattern.fullmatch(p) and row['sha256']=='e3827df07b3cb8baa7a1f478c0d0f492be62f93f096d4b8e265d4d69e5565b9e',
                'Path escaped isolated TRAIN cache scope')
        for k in FIELDS:row[k]=int(row[k])
        require(row['device']==os.stat('/').st_dev and row['nlink']==1 and row['bytes']==508957 and
                (row['device'],row['inode']) not in protected,'Protection conflict')
    return rows,kept,plan.get('local_skips',{})

def extra_check(row, protected):
    d=Path(row['server_path']).parent.parent
    require(d.resolve(strict=True)==d and digest(evidence(d.parent.parent/'DONE.json'))==row['done_sha256'],'Terminal drift')
    raw=evidence(d/'manifest.json')
    require(digest(raw)==row['generation_sha256'],'Generation changed')
    expected={'manifest_sha256':digest(json.dumps(json.loads(raw),sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())}
    for f in (d/'retire_begin.json',d/'retire_commit.json',d.parent/'_commits'/(d.name+'.json')):
        require(json.loads(evidence(f))==expected,'Retirement binding changed')
    require(all(not os.path.lexists(d/f'batch_{i:03d}.packet') for i in range(21)),'Epoch payload reappeared')

# Persistent read-only NVML process query, with the original nvidia-smi checks at both boundaries.
import ctypes as C
_nvml=C.CDLL('libnvidia-ml.so.1')
require(_nvml.nvmlInit_v2()==0,'GPU init query failed')
_devices=C.c_uint()
require(_nvml.nvmlDeviceGetCount_v2(C.byref(_devices))==0 and _devices.value==1,'GPU count')
_handle=C.c_void_p()
require(_nvml.nvmlDeviceGetHandleByIndex_v2(0,C.byref(_handle))==0,'GPU handle unavailable')
def check_idle():
    count=C.c_uint()
    require(_nvml.nvmlDeviceGetComputeRunningProcesses_v3(_handle,C.byref(count),None)==0 and count.value==0,'GPU activity')

_original_message=message
def message(limit=8000000,deadline=60):
    return _original_message(limit=limit,deadline=deadline)

if __name__=='__main__':
    sys.exit(main())
"""

def remote_body():
    from cache_scope import REMOTE as common
    check(sha(original)=='623b5cb7cec4ba5bb0c6ae7341381a79398dd85b1c1ad17f016f51cbc3850696','Phase 5 runner changed')
    before=original.read_text(encoding='utf8').split("if __name__ == '__main__':")[0]
    before=before.replace("require(not gpu(), 'GPU compute became active before unlink')","check_idle()")
    before=before.replace("execute_r3_277","execute_retired_2861")
    return before+common.split('def examine(')[0]+REMOTE

def ssh():
    body=remote_body().encode()
    code="import base64,zlib;exec(zlib.decompress(base64.b64decode(%r)))"%base64.b64encode(zlib.compress(body)).decode()
    return controller_ssh()[:-1]+[controller.PYTHON+' -c '+shlex.quote(code)]

def gate():
    p=DEST/'GATE.json'
    check(sha(p)=='1103a6d63b08e2d0495ee6cca398b87bcbfe230dd7b54af3449709bfa3b0407d','Gate changed')
    g=load(p)
    check(g['manifest_sha256']==MANIFEST and g['status']=='PASS' and g['count']==2861,'Cache scope')
    check(sha(R/'cache-sweep.json')==g['inventory_sha256'] and sha(R/'protection/PROTECTED_AFTER.json')==g['protected_sha256'],'Protection evidence')
    check(all(sha(R.parents[1]/k)==v for k,v in g['index'].items()),'Index changed')
    check(sha(DEST/'LOCAL_ARCHIVE_PREFLIGHT.json')==PREFLIGHT,'Archive checks changed')
    return sha(p)

def inputs():
    p=DEST/'AUTHORIZED_MANIFEST.csv'
    check(sha(p)==sha(R/'retired_candidates.csv')==MANIFEST,'Roster drift')
    return p,rows(p),controller.protection()

def preflight(x):
    data=load(DEST/'LOCAL_ARCHIVE_PREFLIGHT.json')
    packages={Path(p['archive']):p for p in data['packages']}
    check(len(packages)==35 and data['csv_sha256']==MANIFEST and data['verified_count']==2861,'Coverage')
    check(all(controller.matching_member(row,data['item_by_path'][row['server_path']])
              and controller.archive_unchanged(row,packages) for row in x),'Member identity')
    return {},packages,PREFLIGHT

controller_ssh=controller.ssh
controller.ssh=ssh
controller.RUN=DEST
controller.MANIFEST_SHA=MANIFEST
controller.dependency_gate=gate
controller.inputs=inputs
controller.local_preflight=preflight

def run(mode,args):
    if mode=='before':
        gate()
        preflight(inputs()[1])
        controller.read_only(DEST/'BEFORE_READONLY.json')
        controller.dry_run(DEST/'DRY_RUN.json')
    elif mode=='execute':
        from inspect import getsource
        check(load(DEST/'DRY_RUN.json')['checked']==2861 and load(DEST/'DRY_RUN.json')['protected']==167,'Dry-run required')
        src=getsource(controller.run_exec).replace('execute_r3_277','execute_retired_2861').replace("['present']==277","['present']==2861")
        check(args[0].isidentifier() and all(x.isidentifier() for x in args),'Invalid attempt id')
        save(DEST/(args[0]+'_source.json'),dict(driver=sha(Path(__file__)),control=sha(Path(controller.__file__)),
            remote=digest(remote_body().encode()),manifest=MANIFEST))
        exec(src,controller.__dict__)
        controller.run_exec(DEST/args[0],args[1:])
    elif mode=='after':
        for name in ['POST_DELETE_READONLY_CHECK.json','INDEPENDENT_POST_DELETE_CANDIDATES.json']:
            if not (DEST/name).exists():controller.read_only(DEST/name)
        sys.argv=['build_receipts.py',*args]
        import build_receipts
    elif mode=='archive':
        import VERIFY_LOCAL_ARCHIVES as v
        v.PINNED_SHA256=MANIFEST
        v.PINNED_ROWS=2861
        import VERIFY_ARCHIVES_AFTER as post
        sys.argv=['post','--csv',str(DEST/'AUTHORIZED_MANIFEST.csv'),'--preflight',str(DEST/'LOCAL_ARCHIVE_PREFLIGHT.json'),
                  '--preflight-sha256',PREFLIGHT,'--output',str(DEST/'ARCHIVES_AFTER.json')]
        sys.exit(post.main())
    else:
        raise ValueError(mode)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
