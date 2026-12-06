"""Seal the approved E171 resume state and original E172–E200 H200 inputs."""
import hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path,PurePosixPath

base=Path('/root/autodl-tmp')
work=Path(sys.argv[1])
if (work.parent.parent != base or not work.parent.name.startswith('pcss171r_')
        or work.name != 'run' or work.parent.resolve(strict=True) != work.parent):
    raise ValueError('Expected a fresh isolated repair continuation root')
formal=base/'pcss_v04_continue_h200_seed42_20261130'
an=formal/'pilot_an'
seal=base/'pcssc_h200_control_20261130'
pilot_control=base/'pcss_v04_pilot_control_20261130'
historical=base/'borescope-exp18-formal-41e09fe'
legacy='8b90519ff7f0fc7281bc71ffb21eab8c614fd97d'

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def digest(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def check(p,h):
    actual=sha(p)
    if p.resolve(strict=True)!=p or not p.is_file() or actual!=h:
        raise ValueError(f'Original artifact mismatch: {p} ({actual})')

def git(*args):
    return subprocess.check_output(['git','--no-optional-locks','-C',str(historical),*args],text=True).strip()

assert git('rev-parse','HEAD')=='41e09feb84f53938ef4a15503167272c7c44e05f'
assert not git('status','--porcelain','-uno')
approved=base/'pcss171r_UqIsme4Q/run/deliverables'
pilot_a=formal/'pilot_a'
snapshot_sha='cd1e111dac75b2494b31f2fe69b770a998a7b89719ef7c490f0f627dd832d7cd'
seed_bytes=46_933_540
start_files={
    'inputs/E171.pt':(approved/'checkpoints/E171.pt',snapshot_sha),
    'inputs/E171_RESUME_RECEIPT.json':(approved/'E171_RESUME_RECEIPT.json','98ae32a091ebe304bfc7478161ccbf09567b14974efd464926302e0946d5db2e'),
    'inputs/a_steps.jsonl':(pilot_a/'steps.jsonl','b251ae98e43a33216ce9ba7ab6e2198d07a8e99e3464d2f418f14648a6acef2a'),
    'inputs/PILOT_A_ACCEPTED.json':(pilot_a/'ACCEPTED.json','6616ab877d1b700470653367d3a1fe21c24b573bd98d987a2f5c4c8e834a5c98'),
    'inputs/CONFIG.json':(formal/'CONFIG.json','adce4d749bc004c3dd8c7b97c85a29760b48ee20d824ef5c707580754ced9ed4'),
    'inputs/START.json':(an/'START.json','b46918249c2b57f93c8819ae4732a15d513d149c0c2298fc3561a84740b665b8'),
    'inputs/HOLD_E171_RECEIPT.json':(an/'HOLD_E171_RECEIPT.json','99470bad4c9401953e4562758f881cb9257225726fb0b81e965011e7e7310efb'),
    'inputs/RECOVERY_HOLD.json':(formal/'RECOVERY_HOLD.json','d72403f047252e7842ecad8d1bd62ee72dbe9a76596213119e3ab0bcf60caf49'),
}
# The historical native producer authenticates every opened chunk against this summary.
# Bind the exact E172-E200 references now for the isolated post-run integrity receipt.
frozen_root=base/'exp18_gpu_engineering_v2/formal_inputs_h200_seed42'
summary_path=frozen_root/'summary.json'
summary_sha='205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b'
readonly={
    summary_path:summary_sha,
    base/'borescope-new-seg-repro/weights/yolo11n-seg.pt':'55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152',
    Path('/root/exp17_r5_gate_20261124_v5/runtime_config.json'):'1d90672b5ae86d2d2c6a64bf7326bdfefe35ae473b86c6ef579ee66f67b9b763',
}
check(summary_path,summary_sha)
summary=json.loads(summary_path.read_bytes())
assert summary['status']=='CPU_DATA_READY_GPU_PENDING'
assert summary['horizon']==summary['completed_epochs']==len(summary['commits'])==200
for epoch in range(171,200):
    commit=summary['commits'][epoch]
    name=commit['chunk']
    assert commit['epoch']==epoch and PurePosixPath(name).name==name and name.endswith('.jsonl.gz')
    frozen_epoch=frozen_root/'epochs'/name
    assert not frozen_epoch.is_symlink() and frozen_epoch.stat().st_size==commit['bytes']
    readonly[frozen_epoch]=commit['chunk_sha256']

archives={
    'legacy':(pilot_control/f'pilot-{legacy}.tar','a8a00d85e4e2db97e2fe1e64e490de58f33ad3416f67e0b49c92726d93d3c92c',None),
    'continuation':(seal/'code.tar','9f814bc0c83317a51657df6f0346d2ac2358d7a1b0a1f9bf15ee788c6af6a91b',
      {'continuation_packets.py','continuation_report.py','continuation_restore.py','continuation_run.py'}),
    'recovery':(seal/'recovery.tar','7c5f18917c178fd057b8b5ec30bc9223fb5a822d48aadf35a532337e5152f7e6',
      {'continuation_e55_recover.py','continuation_e55_restore.py'}),
}
for p,h in readonly.items(): check(p,h)
for p,h,_ in archives.values(): check(p,h)
for p,h in start_files.values(): check(p,h)
resume=json.loads((approved/'E171_RESUME_RECEIPT.json').read_bytes())
native=resume['native_receipt']
assert (resume['status'],resume['cpu_roundtrip'])==('PASS_E171_CHECKPOINT','EXACT')
assert (
    resume['epoch'],resume['step'],resume['next_epoch'],resume['next_batch_index'],resume['next_step']
)==(171,3591,172,0,3592)
assert resume['checkpoint_sha256']==native['sha256']==snapshot_sha
assert resume['bytes']==native['bytes']==seed_bytes==(approved/'checkpoints/E171.pt').stat().st_size
assert (native['file'],native['epoch'],native['step'])==('checkpoints/E171.pt',171,3591)
assert resume['required_continuation_precision']=='Proto.cv2 local FP32 A/N'
a_accept=json.loads((pilot_a/'ACCEPTED.json').read_bytes())
assert a_accept['status']=='PASS' and a_accept['arm']=='pilot_a' and a_accept['last_step']==4200
assert a_accept['steps_sha256']==start_files['inputs/a_steps.jsonl'][1] and a_accept['TEST']==0
with (pilot_a/'steps.jsonl').open(encoding='utf-8') as stream:
    rows=[row for row in map(json.loads,stream) if row['step']>=3592]
assert [row['step'] for row in rows]==list(range(3592,4201))
assert all(row['amp_skips']==0 for row in rows)
# Match ContinuedPackets' two-GiB epoch cap plus six-GiB free-space reserve.
staged_bytes=sum(path.stat().st_size for path,_ in start_files.values())
required_bytes=staged_bytes+8*(1<<30)
if work.exists() or shutil.disk_usage(base).free < required_bytes:
    raise ValueError('Continuation path is not fresh or lacks staged inputs, one bounded TRAIN epoch and reserve')
work.mkdir()
for sub in ('inputs','modules','runtime','deliverables'):
    (work/sub).mkdir(exist_ok=False)
for suffix,(p,h) in start_files.items():
    target=work/suffix
    with p.open('rb') as stream,target.open('xb') as out:
        shutil.copyfileobj(stream,out,4*1024*1024)
    check(target,h)
module_hashes={}
for label,(tar,archive_sha,expected) in archives.items():
    dest=work/'modules'/label
    dest.mkdir()
    selected={}
    with tarfile.open(tar,'r:') as t:
        for m in t:
            posix=PurePosixPath(m.name)
            if posix.is_absolute() or '..' in posix.parts:
                raise ValueError('Unsafe source archive member')
            if not(m.isfile() and len(posix.parts)==3 and posix.parts[:2]==('tools','pcss_v04')
                   and posix.suffix=='.py' and (expected is None or posix.name in expected)):
                continue
            target=dest.joinpath(*posix.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(m) as src,target.open('xb') as out:
                shutil.copyfileobj(src,out)
            selected[posix.name]=sha(target)
    if expected is not None and set(selected)!=expected:
        raise ValueError('Historical source overlay is incomplete')
    module_hashes[label]=selected
assert digest(module_hashes['legacy'])=='ebca2dde6d8f3668809482699ddbc104656e308c033878be5fd3534f5bc5de2f'
config=json.loads((work/'inputs/CONFIG.json').read_bytes())
assert config['source_sha256']==digest(module_hashes['continuation'])
reportcopy=pilot_control/'report_repair/tools/pcss_v04/pilot_report.py'
reportsha='e949d1f31bf611cf2d1b44341be6de052362f9e0b86eb0440c4b2969540a793d'
check(reportcopy,reportsha)
dst=work/'modules/report_repair/tools/pcss_v04/pilot_report.py'
dst.parent.mkdir(parents=True,exist_ok=False)
with reportcopy.open('rb') as src,dst.open('xb') as out: shutil.copyfileobj(src,out)
check(dst,reportsha)
weight=pilot_control/'code/results/pcss_v04/class_weights_20261129/weights.json'
check(weight,'81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe')
result={'status':'PASS','work':str(work),'archived_code_sha256':{k:h for k,(_,h,_) in archives.items()},
        'authentic_source_files':module_hashes,'validation_repair_module_sha256':reportsha,
        'historical_native_git_head':git('rev-parse','HEAD'),'immutable_readonly':{str(p):h for p,h in readonly.items()},
        'input_copies':{k:{'source':str(path),'sha256':h} for k,(path,h) in start_files.items()},
        'experimental_actions':{'model_forwards':0,'train_updates':0,'VAL':0,'TEST':0}}
with (work/'deliverables/ISOLATED_INPUT_BINDINGS.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
print(json.dumps({'status':'PASS','work':str(work),'inputs':len(start_files),'source_modules':sum(map(len,module_hashes.values()))+1}))
