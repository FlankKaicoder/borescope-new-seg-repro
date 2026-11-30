"""Audit the sealed Pilot-AN E171 stop without executing a model or evaluator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import point
from tools.exp18.storage_journal import fsync_directory, lease

from . import continuation_report as report
from .continuation_packets import reference


ARM = 'pilot_an'
CHECKPOINT_EPOCH, CHECKPOINT_STEP = 170, 3570
LAST_STEP, FAILED_STEP = 3571, 3572
FAILED_LOG_SHA = '522ce33c784823dff4f899ad4b85016fcf3b147726dc3ebcbb61d01268606f10'
HOLD_SHA = 'd72403f047252e7842ecad8d1bd62ee72dbe9a76596213119e3ab0bcf60caf49'
CHECKPOINT_SHA = 'b63f4df43353e6528d98f74751ce934d1e820a4520671fbae265db7e1c8043a7'


def _audit(root, original, worker_log):
    import torch
    from tools.exp18.checkpoint import state_hash

    torch.set_num_threads(2)
    pilot = report.pilot
    owned = root / ARM
    require(not any(path.exists() for path in (root / 'COMPLETE.json', owned / 'DONE.json', owned / 'ACCEPTED.json')),
            'Stopped Pilot-AN has an unexpected completion marker')
    hold_path = root / 'RECOVERY_HOLD.json'
    require(sha256(hold_path) == HOLD_SHA and sha256(worker_log) == FAILED_LOG_SHA,
            'Original numerical HOLD or worker log differs')
    hold = pilot.read_json(hold_path)
    require(hold['arm'] == ARM and hold['traceback'].rstrip().endswith('ValueError: Nonfinite J1 yolo')
            and 'finite_loss(forward)' in hold['traceback'], 'HOLD is not the expected pre-backward YOLO nonfinite error')
    acceptance = report.accept(root, 'pilot_a', original, write=False)
    start = pilot.read_json(owned / 'START.json')
    report.validate_config(root, original, start)
    require(start['prior_acceptance_sha256'] == sha256(root / 'pilot_a/ACCEPTED.json'), 'AN serial A gate changed')
    before = pilot.load_arm(original, ARM, verify_binary=False)
    restored = report.validate_source(start, before, owned, verify_binary=True)
    paths = {kind: owned / f'{kind}.jsonl' for kind in ('steps', 'epochs')}
    hashes = {kind: sha256(path) for kind, path in paths.items()}
    rows = {kind: pilot.read_jsonl(paths[kind], hashes[kind]) for kind in paths}
    steps, epochs = rows['steps'], rows['epochs']
    require([row['step'] for row in steps] == list(range(1051, LAST_STEP + 1)) and steps[-1]['epoch'] == 171
            and steps[-1]['batch_index'] == 0 and epochs[-1]['step'] == CHECKPOINT_STEP,
            'Stopped AN journal does not close with the first successful E171 update')
    with patch.object(pilot, 'UPDATES', LAST_STEP):
        selected_all = pilot.validate_steps([*before['steps'], *steps], ARM)
    report.validate_first_step(restored, steps[0])
    a_steps = pilot.read_jsonl(root / 'pilot_a/steps.jsonl', acceptance['steps_sha256'])
    report.compare_steps(a_steps[:len(steps)], steps)
    with patch.multiple(report, LAST_EPOCH=CHECKPOINT_EPOCH, VAL_EPOCHS=tuple(range(55, CHECKPOINT_EPOCH + 1, 5))):
        evaluated, checkpoints = report.validate_epochs(epochs, owned, start, before['val_identity'], verify_binary=True)
    actual_val = set(path.name for path in (owned / 'val').glob('validation_*.json'))
    require(actual_val == {f'validation_{epoch:03d}_{job}.json' for epoch, jobs in evaluated.items() for job in jobs}
            and len(actual_val) == 96, 'Unexpected VAL result outside sealed E55–E170')
    checkpoint = checkpoints[CHECKPOINT_EPOCH]
    path = pilot.receipt_path(owned, checkpoint)
    require(checkpoint['sha256'] == CHECKPOINT_SHA and not (owned / 'checkpoints/E171.pt').exists(),
            'Stopped AN complete recovery boundary changed')
    record = torch.load(path, map_location='cpu', weights_only=True)
    require(record['bindings'] == start['bindings'] and (record['epoch'], record['step']) == (CHECKPOINT_EPOCH, CHECKPOINT_STEP)
            and record['ema']['updates'] == CHECKPOINT_STEP and record['ema']['head_active_updates'] == steps[-2]['decoder_updates']
            and record['scaler']['scale'] == 2. and record['scaler']['_growth_tracker'] == CHECKPOINT_STEP - 2000
            and checkpoint['role_state_sha256'] == {'MASTER': state_hash(record['state']), 'EMA': state_hash(record['ema']['state'])},
            'Retained E170 checkpoint counters or role tensors disagree')
    failed = reference(170)[1]
    schedule = point(FAILED_STEP, 200)
    require(failed['native']['step'] == FAILED_STEP and failed['native']['images'] == schedule['images'],
            'Sealed input identity of the failed step differs')
    guard_steps = sum(row['n_bn_unchanged'] is True for row in steps)
    require(guard_steps == sum(row['normal_images'] > 0 for row in steps)
            and sum(row['amp_skips'] for row in steps) == 0, 'Prior successful updates have an AMP or BN guard discrepancy')
    return {'schema': 'PCSS_V04_H200_CONTINUATION_STOP_V1', 'status': 'HOLD_NONFINITE_YOLO', 'arm': ARM,
            'at': hold['at'], 'failed_update': FAILED_STEP, 'failed_update_position_source': 'next ordered update after sealed 3571',
            'failed_update_entered_backward_or_optimizer': False, 'amp_skip_on_failed_update': False,
            'last_executed_update': LAST_STEP, 'last_checkpoint_epoch': CHECKPOINT_EPOCH,
            'last_checkpoint_step': CHECKPOINT_STEP, 'last_checkpoint': checkpoint,
            'last_checkpoint_grad_scaler': record['scaler'], 'last_checkpoint_ema_updates': record['ema']['updates'],
            'last_checkpoint_decoder_updates': record['ema']['head_active_updates'],
            'last_executed_step_sha256': digest(steps[-1]), 'last_fully_checkpointed_step_sha256': digest(steps[-2]),
            'complete_new_epochs': len(epochs), 'completed_val': len(actual_val),
            'committed_updates_since_e50': len(steps), 'new_updates_in_full_epochs': CHECKPOINT_STEP - 1050,
            'steps_sha256': hashes['steps'], 'epochs_sha256': hashes['epochs'],
            'recovery_hold_sha256': HOLD_SHA, 'worker_recovery_log_sha256': FAILED_LOG_SHA,
            'prior_a_acceptance_sha256': start['prior_acceptance_sha256'], 'cross_arm_inputs_verified': len(steps),
            'evaluator_identity': before['val_identity'], 'selected_class_exposures_total_through_3571': selected_all,
            'training_totals_after_e50': pilot.totals(steps), 'n_bn_unchanged_steps': guard_steps, 'amp_skips_committed': 0,
            'failed_batch': {**schedule, 'native_batch_sha256': failed['native']['augmented_tensors_sha256'],
                             'ordered_sources_sha256': failed['native']['ordered_sources_sha256'],
                             'matching_sha256': failed['matching']['sha256'], 'matched_pairs': len(failed['matching']['a_rows']),
                             'trace_sha256': digest([trace['trace_sha256'] for trace in failed['traces']]),
                             'n_replay_sha256': digest(failed['N_replay'])},
            'nonfinite_component': 'yolo', 'nan_or_inf_type_not_logged': True, 'TEST': 0}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--original', required=True, type=Path)
    cli.add_argument('--worker-log', required=True, type=Path)
    opts = cli.parse_args()
    root, original = report.bound_roots(opts.root, opts.original)
    with lease(root, create=False):
        output = root / ARM / 'HOLD_E171_RECEIPT.json'
        result = _audit(root, original, opts.worker_log)
        if output.exists():
            require(json.loads(output.read_bytes()) == result, 'Previously published numerical HOLD receipt differs')
        else:
            write_json_exclusive(output, result)
            fsync_directory(output.parent)
        print(output, sha256(output), flush=True)


if __name__ == '__main__':
    main()
