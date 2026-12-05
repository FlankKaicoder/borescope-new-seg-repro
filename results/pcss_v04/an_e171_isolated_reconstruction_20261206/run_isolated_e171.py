"""One authorized PCSS Pilot-AN reconstruction and conditional forensic forward."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
from collections import Counter
from datetime import datetime
from unittest.mock import patch

ROOT = Path('/root/autodl-tmp/pcss_an_e171_isolated_20261206')
OUT = ROOT/'deliverables'
INPUT = ROOT/'inputs'
BASE = Path('/root/autodl-tmp')
CONTROL = BASE/'pcss_v04_pilot_control_20261130'
HIST = BASE/'borescope-exp18-formal-41e09fe'
MODULES = ROOT/'modules'
COCO = BASE/'borescope-new-seg-repro/weights/yolo11n-seg.pt'
WEIGHTS = CONTROL/'code/results/pcss_v04/class_weights_20261129/weights.json'
ORIGINAL_START = BASE/'pcss_v04_pilot_seed42_20261130/pilot_an'
EXPECTED_3571 = '60cee03b5172eb5487ebe349dc23fff15d63d2bfdca9dde9e1ed0151b0b5b010'
ORIGINAL_E170 = 'b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7'
STEP1, STEP2 = 3571, 3572
EPOCH = 171
CANDIDATE_LR = [0.0015850000000000003]*3
COUNTS = {'Update3571_called':0,'Update3572_forward_called':0,'Update3572_backward':0,
          'Update3572_AdamW':0,'Update3572_GradScaler':0,'Update3572_EMA':0,'VAL':0,'TEST':0}


def stamp():
    return datetime.now().astimezone().isoformat()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(name, record):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(record,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def set_runtime():
    scratch=ROOT/'runtime'
    dirs={'YOLO_CONFIG_DIR':'ultralytics','XDG_CACHE_HOME':'cache','TORCH_HOME':'torch',
          'MPLCONFIGDIR':'matplotlib','TORCHINDUCTOR_CACHE_DIR':'inductor','TRITON_CACHE_DIR':'triton',
          'CUDA_CACHE_PATH':'cuda','TMPDIR':'tmp'}
    for env,name in dirs.items():
        p=scratch/name
        p.mkdir(exist_ok=True)
        os.environ[env]=str(p)
    os.environ['TMP']=os.environ['TEMP']=os.environ['TMPDIR']
    os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(MODULES/name) for name in ('recovery','continuation','report_repair','legacy')]+[str(HIST)]


def activate_guard():
    from tools.exp18.guards import TrainOnlyGuard,configure_retained_tempdir,configure_tensor_ipc
    configure_tensor_ipc(configure_retained_tempdir(Path(os.environ['TMPDIR'])))
    guard=TrainOnlyGuard((ROOT,),raw_roots=('/root/autodl-tmp/损伤训练数据集',))
    val_parts={'val','validation','val_runtime','val_split','val_restored'}
    def path(value, directory_fd=-1):
        if not isinstance(value,(str,bytes,os.PathLike)):
            return value
        candidate=Path(os.fsdecode(value))
        if not candidate.is_absolute() and isinstance(directory_fd,int) and directory_fd>=0:
            candidate=Path(os.readlink(f'/proc/self/fd/{directory_fd}'))/candidate
        return candidate
    def reading(value):
        if isinstance(value,(str,bytes,os.PathLike)):
            p=Path(os.fsdecode(value))
            parts={x.lower() for q in (p,p.resolve()) for x in q.parts}
            require(not parts & val_parts,'VAL read attempted outside scope')
        guard.check_read(value)
    def writing(value):
        if isinstance(value,(str,bytes,os.PathLike)) and Path(os.fsdecode(value))==Path('/dev/null'):
            return
        guard.check_write(value)
    def audit(event,args):
        if event=='open':
            name,mode,flags=args
            mutating=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (
                isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            (writing if mutating else reading)(name)
        elif event in ('os.scandir','os.listdir'):
            reading(args[0])
        elif event in ('os.remove','os.rmdir','os.truncate'):
            raise PermissionError('Server file deletion and truncation are outside this run')
        elif event in ('os.mkdir','os.chmod'):
            writing(path(args[0],args[2]))
        elif event=='os.rename':
            writing(path(args[0],args[2]))
            writing(path(args[1],args[3]))
        elif event in ('os.link','os.symlink'):
            raise PermissionError('No file link operations in this isolated run')
    sys.addaudithook(audit)
    return guard


def versions(torch,torchvision,ultralytics):
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Original single CUDA device unavailable')
    require(torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 3080 Ti'
            and torch.__version__=='2.8.0+cu128' and torchvision.__version__=='0.23.0+cu128'
            and ultralytics.__version__=='8.4.117' and torch.version.cuda=='12.8'
            and torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32,
            'Pinned original CUDA/framework topology or initial TF32 policy differs')
    free,total=torch.cuda.mem_get_info(0)
    require(free>=7514095616,'Available GPU memory is below the original measured AN peak reserve')
    disk=os.statvfs(ROOT)
    return {'python':sys.version.split()[0],'torch':torch.__version__,'torchvision':torchvision.__version__,
        'ultralytics':ultralytics.__version__,'cuda_build':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
        'gpu':torch.cuda.get_device_name(0),'gpu_count':torch.cuda.device_count(),'gpu_memory_free_bytes':free,
        'gpu_memory_total_bytes':total,'historical_peak_reserved_bytes':7514095616,
        'disk_available_bytes':disk.f_bavail*disk.f_frsize}


def check_source_inputs(binding):
    for relative,row in binding['input_copies'].items():
        require(sha(ROOT/relative)==sha(row['source'])==row['sha256'],'Input copy or original changed: '+relative)
    for path,digest in binding['immutable_readonly'].items():
        require(sha(path)==digest,'Frozen read-only input changed: '+path)
    for label,rows in binding['authentic_source_files'].items():
        for name,value in rows.items():
            require(sha(MODULES/label/'tools/pcss_v04'/name)==value,'Historical deployed module changed: '+name)
    require(sha(MODULES/'report_repair/tools/pcss_v04/pilot_report.py')==binding['validation_repair_module_sha256'],
            'Expected deployed report helper bytes')
    require(sha(WEIGHTS)=='81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe',
            'Frozen PCSS weights identity differs')


def restore_e170(run,exact,torch,bindings,checkpoint,terminal,zero):
    from tools.exp18.checkpoint import _tree,state_hash
    record=torch.load(INPUT/'E170.pt',map_location='cpu',weights_only=True)
    require(sha(INPUT/'E170.pt')==ORIGINAL_E170==checkpoint['sha256']
            and record['bindings']==bindings and checkpoint==terminal['last_checkpoint']
            and set(record)==exact.STATE_KEYS and record['schema']=='PCSS_V04_PILOT_CHECKPOINT_V1'
            and record['epoch']==checkpoint['epoch']==170 and record['step']==checkpoint['step']==3570,
            'Original full checkpoint identity failed')
    _tree(record)
    master,average=record['state'],record['ema']
    require(master.keys()==average['state'].keys() and any(name.startswith('pcss_decoder.') for name in master)
            and all(tensor.shape==average['state'][name].shape and tensor.dtype==average['state'][name].dtype
                    for name,tensor in master.items()),
            'E170 role layout differs')
    roles=record['role_state_sha256']
    require(roles==checkpoint['role_state_sha256']=={'MASTER':state_hash(master),'EMA':state_hash(average['state'])}
            and average['updates']==zero['ema_updates']==terminal['last_checkpoint_ema_updates']==3570
            and average['head_active_updates']==zero['decoder_updates']==terminal['last_checkpoint_decoder_updates']==3319
            and record['scaler']==terminal['last_checkpoint_grad_scaler'],
            'E170 sealed role, decoder or scaler state differs')
    schedule=record['scheduler']
    require(schedule['last_epoch']==169 and schedule['_last_lr']==zero['lr']
            and [g['lr'] for g in record['optimizer']['param_groups']]==zero['lr'],
            'E170 scheduler cursor differs from original update')
    master_bn=exact._bn(master,role='MASTER')
    average_bn=exact._bn(average['state'],role='EMA')
    hashes={'MASTER':roles['MASTER'],'EMA_model':roles['EMA'],'EMA':state_hash(average),
            'MASTER_BN':state_hash(master_bn),'EMA_BN':state_hash(average_bn)}
    hashes.update({name:state_hash(record[key]) for name,key in (
        ('AdamW','optimizer'),('LambdaLR','scheduler'),('GradScaler','scaler'),('RNG','rng'),('backend','backend'))})
    accepted=exact._bound_json(ORIGINAL_START/'ACCEPTED.json',exact.ACCEPTANCE_SHA256['pilot_an'])
    historic_init=exact._bound_json(ORIGINAL_START/'START.json',accepted['start_sha256'])
    adapter,actual_init=run.pilot_run.init_state(COCO,WEIGHTS)
    require(actual_init=={key:historic_init[key] for key in actual_init},'Original model and Decoder builder identities changed')
    source={'source_checkpoint_sha256':checkpoint['sha256'],'checkpoint_payload_sha256':state_hash(record),
            'bindings':bindings,'state_hashes':hashes,'initialization':actual_init}
    with patch.multiple(exact,EPOCH=170,STEP=3570,ACTIVE_STEPS=3319):
        restored=exact.restore_adapter(adapter,record,source_evidence=source)
    restored['status']='EXACT_ORIGINAL_E170_RESTORE_PASS'
    restored['scaler']=record['scaler']
    restored['scheduler']=schedule
    restored['restored_backend']=record['backend']
    publish('E170_RESTORE_RECEIPT.json',restored)
    return adapter,restored,master_bn


def post_state(adapter,bindings,record,clock):
    from tools.exp18.checkpoint import _tree,_rng_for_safe_pickle,backend_state,state_hash
    master=_tree(adapter.model.state_dict(),native=True)
    avg=_tree(adapter.ema.state_dict(),native=True)
    result={'schema':'PCSS_V04_E171_ISOLATED_RECONSTRUCTION_STATE_V1','bindings':bindings,
        'epoch':EPOCH,'step':clock,'batch_index':0,'state':master,'ema':avg,
        'optimizer':_tree(adapter.optimizer.state_dict(),native=True),'scheduler':adapter.scheduler.state_dict(),
        'scaler':adapter.scaler.state_dict(),'rng':_rng_for_safe_pickle(native=True),'backend':backend_state(),
        'model_config':adapter.model.yaml,'class_names':dict(adapter.model.names),
        'role_state_sha256':{'MASTER':state_hash(master),'EMA':state_hash(avg['state'])},
        'original_E170_checkpoint_sha256':ORIGINAL_E170,
        'cursor':{'epoch':171,'stage_step':STEP1,'next_batch_index':1,'next_step':STEP2,
                  'sealed_packet_manifest_sha256':sha(INPUT/'packets/manifest.json'),'trace_sha256':record['trace_sha256'],
                  'n_replay_sha256':record['n_replay_sha256'],'roi_target_sha256':record['roi_target_sha256']}}
    _tree(result)
    return result


def changes(old,new):
    mismatches=[]
    def walk(a,b,key):
        if type(a)!=type(b):
            mismatches.append({'field':key,'history':a,'reconstructed':b})
        elif isinstance(a,dict):
            for item in sorted(set(a)|set(b)):
                if item in a and item in b:
                    walk(a[item],b[item],f'{key}.{item}' if key else item)
                else:
                    mismatches.append({'field':f'{key}.{item}','history':a.get(item),'reconstructed':b.get(item)})
        elif a!=b:
            mismatches.append({'field':key,'history':a,'reconstructed':b,
                               'difference':b-a if not isinstance(a,bool) and isinstance(a,(int,float)) else None})
    walk(old,new,'')
    return mismatches




def gate_packet(run,cursor,index,identity,frozen,reference,position,step):
    require(cursor.next_index==position,'Unexpected preserved E171 packet cursor')
    adapted,selected,native=run._adapt(cursor,index,step)
    evidence=adapted['evidence']
    raw=identity['batches'][position]
    file=INPUT/'packets'/f'batch_{position:03}.packet'
    physical=cursor.manifest['packets'][position]
    source_raw={ 'sha256':sha(file), 'content_sha256':physical['content_sha256'],
                'native_batch_sha256':raw['native']['augmented_tensors_sha256'],
                'raw_packet_replay_trace_sha256':raw['trace_sha256'],
                'raw_packet_n_replay_sha256':raw['normal_replay_sha256'],
                'raw_packet_matching_sha256':raw['matching_sha256'],
                'frozen_e171_reference_sha256':identity['reference_sha256']}
    identity_row={'native_batch_sha256':evidence['native_batch_sha256'],
                  'matching_sha256':evidence['matching_sha256'],'roi_target_sha256':evidence['target_bytes_sha256'],
                  'n_replay_sha256':evidence['normal_replay_sha256'],'trace_sha256':evidence['replay_trace_sha256']}
    require(native==raw['native']==frozen[position]['native']
            and source_raw['sha256']==physical['sha256'] and raw['content_sha256']==physical['content_sha256']
            and all(reference[key]==identity_row[key] for key in identity_row)
            and raw['matching_sha256']==identity_row['matching_sha256']
            and raw['normal_replay_sha256']==identity_row['n_replay_sha256']
            and selected==reference['selected_class_exposures'] and cursor.next_index==position+1,
            'Sealed E171 Batch/Matching/Replay/N/ROI identity differs before original forward')
    return adapted,selected,{'step':step,'batch_index':position,'adapted_identity':identity_row,'raw_packet_identity':source_raw,
                             'native':native,'selected_exposures':selected}


def main():
    from tools.exp18.common import digest
    from tools.exp18.checkpoint import _rng_for_safe_pickle,_tree,state_hash
    from tools.exp18.formal_v2_cache import replay_fingerprint
    from tools.exp18.schedule import point
    from tools.pcss_v04 import continuation_run as run,continuation_packets as cp,continuation_restore as exact,pilot_packets
    from tools.pcss_v04.train_packets import _train_index
    from tools.pcss_v04.integration_cuda import move
    from tools.pcss_v04.train_model import forward_train
    from ultralytics.utils.tal import TaskAlignedAssigner
    import torch
    import torchvision
    import ultralytics
    from forensic_observer import observe_once

    environment=versions(torch,torchvision,ultralytics)
    receipt=read(OUT/'ISOLATED_INPUT_BINDINGS.json')
    check_source_inputs(receipt)
    config=read(INPUT/'CONFIG.json')
    bound=read(INPUT/'START.json')['bindings']
    require(config['profile']==run.PROFILE and config['profile']['lambda']==24.0
            and config['profile']['amp_dtype']=='float16' and config['code_commit']==bound['code_commit']
            and config['source_sha256']==run._overlay_identity()==bound['source_sha256']
            and digest(config['profile'])==bound['config_sha256'] and sha(INPUT/'CONFIG.json')==bound['approval_sha256'],
            'Original continuation config, execution bindings, or study parameters differ')
    require(Path(run.pilot_run.__file__).resolve().is_relative_to(MODULES/'legacy')
            and Path(run.__file__).resolve().is_relative_to(MODULES/'continuation')
            and Path(cp.__file__).resolve().is_relative_to(MODULES/'continuation')
            and Path(exact.__file__).resolve().is_relative_to(MODULES/'continuation'),
            'Historical Python module route was replaced')
    historical={}
    for arm,name,keys in (('an','an_steps.jsonl',{3570,3571}),('a','a_steps.jsonl',{3571,3572})):
        with (INPUT/name).open(encoding='utf-8') as ledger:
            rows=[r for r in map(json.loads,ledger) if r['step'] in keys]
        require({r['step'] for r in rows}==keys and len(rows)==len(keys),'Archived step receipt absent or duplicated')
        historical[arm]={r['step']:r for r in rows}
    zero,expected=historical['an'][3570],historical['an'][3571]
    terminal=read(INPUT/'HOLD_E171_RECEIPT.json')
    epochs=[json.loads(x) for x in (INPUT/'an_epochs.jsonl').read_bytes().splitlines()]
    checkpoint=read(INPUT/'E170.receipt.json')
    require(digest(expected)==terminal['last_executed_step_sha256']==EXPECTED_3571
            and digest(zero)==terminal['last_fully_checkpointed_step_sha256']
            and terminal['status']=='HOLD_NONFINITE_YOLO' and terminal['failed_update']==STEP2
            and epochs[-1]['epoch']==170 and epochs[-1]['checkpoint']==checkpoint
            and expected['lr']==point(STEP1,200)['lr']==point(STEP2,200)['lr']==CANDIDATE_LR,
            'Original journal/cursor/failure binding changed')
    frozen=cp.reference(170)
    identity=read(INPUT/'packets/train_identity.json')
    packet_seal=read(INPUT/'packets/manifest.json')
    packet_spec=read(INPUT/'packets/spec.json')
    require(digest(frozen)==identity['reference_sha256']==packet_spec['reference_sha256']
            =='cc964d88274131368156a7010dd9dd6abd2531685c70e8dd943d7afe4c57c378'
            and identity['epoch']==171 and packet_seal['epoch']==170
            and len(packet_seal['packets'])==len(identity['batches'])==len(frozen)==21
            and packet_spec['bindings']==cp._packet_bindings(bound),'Frozen E171 replay source is not the accepted one')
    require(sha(INPUT/'packets/commit.json')=='175bf978ba73ecd7a15550d9e52c809de33d45af1e8affa3815a142b1f2bf0a9',
            'E171 cache commit changed')
    cursor=pilot_packets.PilotCursor(INPUT/'packets',packet_seal,cp._packet_bindings(bound),
                                    [replay_fingerprint(row,pilot_packets.SOURCE_ARM) for row in frozen])
    index=_train_index()
    adapter,restored,bn_before=restore_e170(run,exact,torch,bound,checkpoint,terminal,zero)
    original_assign=TaskAlignedAssigner._forward
    def cuda_tal(assigner,scores,*rest):
        require(scores.is_cuda,'CUDA OOM: native TAL attempted CPU fallback')
        return original_assign(assigner,scores,*rest)
    with patch.object(TaskAlignedAssigner,'_forward',cuda_tal):
        require(run._enter_epoch(adapter,EPOCH)==CANDIDATE_LR,'E171 LR vector differs')
        adapted,exposures,input1=gate_packet(run,cursor,index,identity,frozen,expected,0,STEP1)
        require(state_hash(_rng_for_safe_pickle(native=True))==restored['restored_state_hashes']['RNG'],
                'Staging Update3571 changed restored RNG')
        publish('BEGIN_UPDATE3571.json',{'started_at':stamp(),'one_original_train_step_authorized':True,
                'environment':environment,'input':input1,'original_ledger_row_sha256':EXPECTED_3571})
        print('BEGIN isolated historical train_step, Update3571',flush=True)
        COUNTS['Update3571_called']+=1
        actual=run.pilot_run.train_step(adapter,adapted,STEP1,'pilot_an',exposures,historical['a'][STEP1])
        publish('UPDATE3571_EXECUTED_ROW.json',actual)
        del adapted
        snapshot=post_state(adapter,bound,actual,STEP1)
        state_path=OUT/'UPDATE3571_RECONSTRUCTED_STATE.pt'
        with state_path.open('xb') as stream:
            torch.save(snapshot,stream)
            stream.flush()
            os.fsync(stream.fileno())
        saved_hash=sha(state_path)
        restored_snapshot=torch.load(state_path,map_location='cpu',weights_only=True)
        require(state_hash(snapshot)==state_hash(restored_snapshot),'Reconstructed complete state round trip failed')
        del restored_snapshot
        with patch.multiple(exact,EPOCH=171,STEP=STEP1,ACTIVE_STEPS=3320):
            names,clocks=exact._check_optimizer_mapping(adapter,snapshot)
        after_bn=exact._bn(snapshot['state'],role='MASTER')
        ema_bn=exact._bn(snapshot['ema']['state'],role='EMA')
        bn_deltas={name:int(after_bn[name])-int(bn_before[name])
                   for name in bn_before if name.endswith('num_batches_tracked')}
        original_scaler=terminal['last_checkpoint_grad_scaler']
        inferred_scaler={**original_scaler,'_growth_tracker':original_scaler['_growth_tracker']+1}
        state_checks={
            'complete_snapshot_roundtrip':True,'parameters_and_serialized_float_domains_finite':True,
            'optimizer_per_parameter_slots_and_clocks_valid':len(clocks)>0,
            'ema_count_3571_and_decoder_3320':snapshot['ema']['updates']==STEP1 and snapshot['ema']['head_active_updates']==3320,
            'A_BN_has_one_step_no_other_counter_jumps':bool(bn_deltas) and any(n==1 for n in bn_deltas.values())
                and all(n in (0,1) for n in bn_deltas.values()),
            'original_N_BN_invariance_observed':actual['n_bn_unchanged'] is True,
            'gradscaler_matches_one_successful_original_update_inference':snapshot['scaler']==inferred_scaler,
            'original_H200_continuation_scheduler':snapshot['scheduler']['last_epoch']==170
                and snapshot['scheduler']['_last_lr']==CANDIDATE_LR,
            'RNG_state_all_four_domains_saved':set(snapshot['rng'])=={'python','numpy','torch','cuda'},
            'original_data_cursor_advanced_to_next_packet_only':cursor.next_index==1,
        }
        ignored_runtime={'seconds','peak_allocated_bytes','peak_reserved_bytes'}
        observed_diff=changes({k:v for k,v in expected.items() if k not in ignored_runtime},
                              {k:v for k,v in actual.items() if k not in ignored_runtime})
        gate=not observed_diff and all(state_checks.values())
        comparison={'status':'PASS_EXACT_RECORDED_FIELDS' if gate else 'HOLD',
            'source_E170_sha256':ORIGINAL_E170,'historical_3571_row_sha256':EXPECTED_3571,
            'history':expected,'reconstructed':actual,'recorded_differences':observed_diff,
            'runtime_only_differences':changes({key:expected[key] for key in ignored_runtime},
                                               {key:actual[key] for key in ignored_runtime}),
            'comparison_policy':'Exact recorded scientific and identity fields. No floating tolerance.',
            'state_sha256':saved_hash,'state_bytes':state_path.stat().st_size,
            'full_reconstructed_payload_fingerprint':state_hash(snapshot),
            'state_checks':state_checks,
            'state_evidence':{'MASTER':snapshot['role_state_sha256']['MASTER'],'EMA':snapshot['role_state_sha256']['EMA'],
                'MASTER_BN':state_hash(after_bn),'EMA_BN':state_hash(ema_bn),
                'A_BN_counters_delta_summary':dict(Counter(bn_deltas.values())),'A_BN_counters_delta_per_layer':bn_deltas,
                'AdamW':state_hash(snapshot['optimizer']),'AdamW_tensor_clocks':dict(Counter(clocks.values())),
                'AdamW_ordered_parameter_names_sha256':digest(names),'GradScaler_before':original_scaler,
                'GradScaler_reconstructed':snapshot['scaler'],'GradScaler_expected_inferred':inferred_scaler,
                'RNG_before':restored['restored_state_hashes']['RNG'],'RNG_after':state_hash(snapshot['rng']),
                'scheduler_sha256':state_hash(snapshot['scheduler']),'backend_sha256':state_hash(snapshot['backend']),
                'input':input1},
            'historical_post_3571_tensor_snapshot_available':False}
        publish('UPDATE3571_COMPARISON.json',comparison)
        print(f'Update3571 reconstructed, state {saved_hash}, comparable field differences {len(observed_diff)}',flush=True)
        if not gate:
            publish('UPDATE3572_LAYER_FORENSICS.json',{'status':'HOLD_UPSTREAM_3571_COMPARISON','forward_calls':0})
            return 'HOLD_3571_COMPARISON'

        expected_failed=terminal['failed_batch']
        counterpart=historical['a'][STEP2]
        require(all(expected_failed[key]==counterpart[key] for key in
                    ('step','epoch','batch_index','images','lr','native_batch_sha256','matching_sha256','trace_sha256','n_replay_sha256')),
                'The failed AN recorded inputs differ from the accepted same-input A ledger')
        adapted,selected,input2=gate_packet(run,cursor,index,identity,frozen,counterpart,1,STEP2)
        require(state_hash(_rng_for_safe_pickle(native=True))==state_hash(snapshot['rng'])
                and all(g['lr']==CANDIDATE_LR[i] for i,g in enumerate(adapter.optimizer.param_groups)),
                'Between-step input staging changed Update3571 RNG or original LR')
        disposable=copy.deepcopy(adapter.model)
        require(disposable.training and state_hash(_tree(disposable.state_dict(),native=True))==snapshot['role_state_sha256']['MASTER']
                and all(p.grad is None for p in disposable.parameters()),'Temporary Update3572 model identity failed')
        batch,regions,aux=move(adapted['native_batch']),adapted['regions'],move(adapted['auxiliary'])
        require(tuple(batch['img'].shape)==(32,3,640,640) and batch['img'].dtype==torch.uint8,'Original Batch32 input changed')
        original_a=batch['img']
        batch['img']=batch['img'].float()/255.
        original_n=aux['normal_images']
        if original_n is not None and original_n.dtype==torch.uint8:
            aux['normal_images']=original_n.float()/255.
        require(state_hash(_rng_for_safe_pickle(native=True))==state_hash(snapshot['rng']),
                'Temporary Update3572 clone and preprocessing changed reconstructed RNG')
        publish('BEGIN_UPDATE3572.json',{'started_at':stamp(),'reconstructed_state_sha256':saved_hash,
              'input':input2,'lr':CANDIDATE_LR,'amp':'cuda FP16','one_forward_only':True})
        print('BEGIN isolated historical Update3572 forward, no backward',flush=True)
        def one_forward():
            require(COUNTS['Update3572_forward_called']==0,'Repeated Update3572 forward forbidden')
            COUNTS['Update3572_forward_called']+=1
            with torch.enable_grad(),torch.autocast('cuda',dtype=torch.float16):
                return forward_train(disposable,batch,regions,arm='pcss',auxiliary=aux,
                                     class_weights=adapter.weights,output_size=(16,16))
        result=observe_once(disposable,one_forward,{'A_uint8':original_a,'A_normalized':batch['img'],
                  'N_uint8':original_n,'N_normalized':aux['normal_images'],
                  'native_targets':{k:t for k,t in batch.items() if k!='img'},
                  'PCSS_ROI':{k:t for k,t in aux.items() if k!='normal_images'}},
                  OUT/'TENSOR_HOOK_LOGS')
        original_master=state_hash(_tree(adapter.model.state_dict(),native=True))
        original_opt=state_hash(_tree(adapter.optimizer.state_dict(),native=True))
        original_ema=state_hash(_tree(adapter.ema.state_dict(),native=True))
        require(original_master==snapshot['role_state_sha256']['MASTER'] and original_opt==state_hash(snapshot['optimizer'])
                and original_ema==state_hash(snapshot['ema'])
                and adapter.scaler.state_dict()==snapshot['scaler'] and adapter.scheduler.state_dict()==snapshot['scheduler']
                and sha(state_path)==saved_hash,'Temporary Update3572 probe affected the reconstructed state')
        result.update({'input':input2,'amp':'cuda FP16','lr':CANDIDATE_LR,'reconstructed_state_sha256':saved_hash,
                      'reconstructed_state_unchanged':True,'call_counts':dict(COUNTS),
                      'historical_observed_failure':'Nonfinite J1 yolo; tensor dtype or sign was not recorded.'})
        publish('UPDATE3572_LAYER_FORENSICS.json',result)
        return 'PRESERVE_ORIGINAL_HOLD'


if __name__=='__main__':
    set_runtime()
    guard=None
    final='HOLD_ISOLATED_RUN'
    failure=None
    try:
        guard=activate_guard()
        final=main()
    except Exception:
        failure=traceback.format_exc()
        print(failure,file=sys.stderr,flush=True)
    try:
        check_source_inputs(read(OUT/'ISOLATED_INPUT_BINDINGS.json'))
        preserved=True
    except Exception:
        preserved=False
        extra=traceback.format_exc()
        failure=(failure+'\n' if failure else '')+extra
    publish('ISOLATED_EXECUTION_RECEIPT.json',{'status':final,'completed_at':stamp(),'call_counts':COUNTS,
        'original_inputs_intact':preserved,'original_Pilot_AN_status':'HOLD','error':failure,
        'guard_counters':guard.events if guard else None})
    print(final,json.dumps(COUNTS),flush=True)
    sys.exit(1 if failure else 0)

