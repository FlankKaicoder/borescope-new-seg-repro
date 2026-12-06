"""Stage authenticated Update3571, sealed E171 TRAIN packets, and historical overlays."""
import hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path,PurePosixPath

base=Path('/root/autodl-tmp')
work=Path(sys.argv[1])
if (work.parent.parent != base or not work.parent.name.startswith('pcss171r_')
        or work.name != 'run' or work.parent.resolve(strict=True) != work.parent):
    raise ValueError('Expected a fresh real retry root')
formal=base/'pcss_v04_continue_h200_seed42_20261130'
an=formal/'pilot_an'
cache=an/'epoch_cache/000120_b81775f50de14939abe5b7356e888e49'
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
start_files={
    'inputs/E170.receipt.json':(an/'checkpoints/E170.receipt.json','0770ab836e58a766a684b98c095694931be01b4ff324a746f18bbb42b6cfed34'),
    'inputs/an_steps.jsonl':(an/'steps.jsonl','8ba9d9dc22a1bbcce544f9856fba90b5328b9b81d2eacf0837a83e3fbde18d72'),
    'inputs/an_epochs.jsonl':(an/'epochs.jsonl','966d0c42520e8838fd85edd08c93beab9d895f46b55dd017269de7bcf85dee07'),
    'inputs/a_steps.jsonl':(formal/'pilot_a/steps.jsonl','b251ae98e43a33216ce9ba7ab6e2198d07a8e99e3464d2f418f14648a6acef2a'),
    'inputs/CONFIG.json':(formal/'CONFIG.json','adce4d749bc004c3dd8c7b97c85a29760b48ee20d824ef5c707580754ced9ed4'),
    'inputs/START.json':(an/'START.json','b46918249c2b57f93c8819ae4732a15d513d149c0c2298fc3561a84740b665b8'),
    'inputs/HOLD_E171_RECEIPT.json':(an/'HOLD_E171_RECEIPT.json','99470bad4c9401953e4562758f881cb9257225726fb0b81e965011e7e7310efb'),
    'inputs/RECOVERY_HOLD.json':(formal/'RECOVERY_HOLD.json','d72403f047252e7842ecad8d1bd62ee72dbe9a76596213119e3ab0bcf60caf49'),
    'inputs/packets/batch_001.packet':(cache/'batch_001.packet','f41e84de086afc70896c3f573c28b48c5c4c22706bca19337856dcad026cb867'),
    'inputs/packets/manifest.json':(cache/'manifest.json','ae30afe92c4887f44cb91daf1f7b7c134ca7c7e53c1c3e4ac6376bb34ab831db'),
    'inputs/packets/train_identity.json':(cache/'train_identity.json','86b1ed88e3ffde70510f0a3cc496af4f00b555982e875bd76c0725b78fac9905'),
    'inputs/packets/spec.json':(cache/'spec.json','a8268a8ba72a1b0cafdd97c4adbb7cb9b18bdb77080b6395b8644ecc530c5023'),
    'inputs/packets/commit.json':(cache.parent/'_commits'/f'{cache.name}.json','175bf978ba73ecd7a15550d9e52c809de33d45af1e8affa3815a142b1f2bf0a9'),
}
manifest_path, manifest_hash = start_files['inputs/packets/manifest.json']
check(manifest_path, manifest_hash)
generation = json.loads(manifest_path.read_text())['packets']
assert len(generation) == 21
for i in range(1, 21):
    name = f'batch_{i:03}.packet'
    assert generation[i]['file'] == name
    start_files['inputs/packets/' + name] = (cache / name, generation[i]['sha256'])
start_files['inputs/UPDATE3571_RECONSTRUCTED_STATE.pt'] = (
    base / 'pcss171r_UmfdMGmW/run/deliverables/UPDATE3571_RECONSTRUCTED_STATE.pt',
    '425b39568533a28819fe263b7c67ef19b19eefa06605c4a67fca55fd072f8f12',
)
readonly={
    base/'exp18_gpu_engineering_v2/formal_inputs_h200_seed42/summary.json':'205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b',
    base/'exp18_gpu_engineering_v2/formal_inputs_h200_seed42/epochs/epoch_170.2c6df34bd9b047bfb4c05b58f522e61f.jsonl.gz':'852a8d910f3e5151d50de3c10e91ce473c54dfb8528ecf21d4002483e4e75860',
    base/'borescope-new-seg-repro/weights/yolo11n-seg.pt':'55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152',
    Path('/root/exp17_r5_gate_20261124_v5/runtime_config.json'):'1d90672b5ae86d2d2c6a64bf7326bdfefe35ae473b86c6ef579ee66f67b9b763',
}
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
if work.exists() or shutil.disk_usage(base).free < sum(p.stat().st_size for p,_ in start_files.values()) + (base/'pcss_v04_continue_h200_seed42_20261130/pilot_an/checkpoints/E170.pt').stat().st_size:
    raise ValueError('Isolation path is not fresh or data disk lacks space for the exact copies and new state')
work.mkdir()
for sub in ('inputs','inputs/packets','modules','runtime','deliverables'):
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
