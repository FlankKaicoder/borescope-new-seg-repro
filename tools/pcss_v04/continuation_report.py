"""Verify existing E51–E200 continuation receipts without opening a model or dataset."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import epoch_seed, point

from . import pilot_report as pilot


ARMS = pilot.ARMS
ROLES = pilot.ROLES
JOBS = pilot.JOBS
FIRST_EPOCH, LAST_EPOCH = 51, 200
SOURCE_STEP = 50 * pilot.BATCHES
FIRST_STEP = SOURCE_STEP + 1
LAST_STEP = LAST_EPOCH * pilot.BATCHES
NEW_UPDATES = LAST_STEP - SOURCE_STEP
VAL_EPOCHS = tuple(range(55, LAST_EPOCH + 1, 5))
VAL_PASSES = len(VAL_EPOCHS) * len(JOBS)
NEW_EXPOSURES = [1271, 2210, 3973, 3577, 1603, 4160]
REPLAY_SUMMARY_SHA256 = '205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b'
RESTORE_DOMAINS = {'MASTER', 'EMA_model', 'EMA', 'MASTER_BN', 'EMA_BN', 'AdamW', 'LambdaLR', 'GradScaler', 'RNG', 'backend'}
FIRST_PACKET_FIELDS = dict(zip(pilot.STEP_IDENTITIES, ('native_batch_sha256', 'matching_sha256', 'target_bytes_sha256',
                                                      'normal_replay_sha256', 'replay_trace_sha256'), strict=True))


def bound_roots(root, original_root):
    root, original = (Path(path).resolve(strict=True) for path in (root, original_root))
    require(root != original and not root.is_relative_to(original) and not original.is_relative_to(root),
            'Continuation and original Pilot directories must be independent')
    return root, original


def validate_source(start, old, directory, *, verify_binary):
    old_dir, old_done = old['directory'], old['done']
    e50 = old_done['endpoint']['checkpoint']
    require(start['original_e50_checkpoint'] == e50 and start['original_acceptance_sha256'] == sha256(old_dir / 'ACCEPTED.json'),
            'Continuation does not bind the original arm E50 and its acceptance')
    accepted = pilot.accepted(old)
    require(pilot.timestamp(start['started_at']) >= pilot.timestamp(accepted['accepted_at']),
            'Continuation started before source arm acceptance')
    if verify_binary:
        pilot.validate_checkpoint(e50, old_dir, epoch=50, verify_binary=True)
    restore_path = pilot.receipt_path(directory, start['restore_receipt'])
    restore = pilot.read_json(restore_path)
    require(restore['status'] == 'EXACT_E50_RESTORE_PASS' and restore['arm'] == start['arm']
            and restore['checkpoint'] == e50 and restore['origin_acceptance_sha256'] == start['original_acceptance_sha256']
            and restore['origin_done_sha256'] == accepted['done_sha256'] and restore['origin_start_sha256'] == accepted['start_sha256']
            and restore['e50_val_identity'] == old['val_identity'], 'E50 restore evidence differs from the accepted source')
    before, after = restore['state_hashes'], restore['restored_state_hashes']
    require(set(before) == RESTORE_DOMAINS and before == after and all(pilot.is_sha(value) for value in after.values())
            and after['MASTER'] == e50['role_state_sha256']['MASTER'] and after['EMA_model'] == e50['role_state_sha256']['EMA'],
            'E50 restore did not prove role state, BN, AdamW, scheduler, scaler, backend and RNG equality')
    journal = restore['journal']
    require(journal['steps_sha256'] == old_done['steps_sha256'] and journal['epochs_sha256'] == old_done['epochs_sha256']
            and journal['committed_steps'] == SOURCE_STEP and journal['committed_epochs'] == FIRST_EPOCH - 1
            and journal['last_step_sha256'] == digest(old['steps'][-1]) and journal['last_epoch_sha256'] == digest(old['epochs'][-1])
            and journal['last_step_replay'] == {key: old['steps'][-1][key] for key in pilot.STEP_IDENTITIES},
            'E50 origin journal versions differ from the accepted replay boundary')
    require(restore['next_cursor'] == {'epoch': FIRST_EPOCH, 'epoch_index': FIRST_EPOCH - 1, 'batch_index': 0, 'step': FIRST_STEP,
               'frozen_replay_summary_sha256': REPLAY_SUMMARY_SHA256, 'schedule': point(FIRST_STEP, 200)}
            and restore['current_scheduler_epoch_index'] == FIRST_EPOCH - 2 and restore['current_lr'] == point(SOURCE_STEP, 200)['lr']
            and restore['ema_updates'] == SOURCE_STEP and restore['decoder_updates'] == accepted['decoder_updates'],
            'E50 restore changed optimizer/EMA or sealed next replay cursor')
    return restore


def validate_start_done(start, done, arm):
    require(start['arm'] == done['arm'] == arm and done['status'] == 'TRAIN_COMPLETE', 'Continuation arm status or identity differs')
    require(start['bindings']['arm_id'] == arm and start['started_at'] == done['started_at']
            and pilot.timestamp(start['started_at']) <= pilot.timestamp(done['finished_at']), 'Continuation arm chronology or binding differs')
    prior = start['prior_acceptance_sha256']
    require(prior is None if arm == 'pilot_a' else pilot.is_sha(prior), 'Prior continuation acceptance binding differs')
    for field, expected in (('new_updates', NEW_UPDATES), ('effective_updates', LAST_STEP), ('val_passes', VAL_PASSES),
                            ('TEST', 0), ('amp_skips', 0)):
        require(type(done[field]) is int and done[field] == expected, f'Incomplete continuation accounting: {field}')


def validate_config(root, original_root, start):
    path = root / 'CONFIG.json'
    marker = pilot.read_json(path)
    profile = {**pilot.read_json(original_root / 'CONFIG.json')['profile'],
               'schema': 'PCSS_V04_E50_H200_CONTINUATION_V1', 'start_epoch': FIRST_EPOCH, 'end_epoch': LAST_EPOCH,
               'start_step': FIRST_STEP, 'end_step': LAST_STEP, 'epochs_per_arm': LAST_EPOCH - FIRST_EPOCH + 1,
               'new_updates_per_arm': NEW_UPDATES, 'val_epochs': list(VAL_EPOCHS), 'formal_h200_authorized': True,
               'retained_checkpoints': 'each scheduled VAL boundary plus rolling recovery'}
    expected = {'arm_id': start['arm'], 'code_commit': marker['code_commit'], 'config_sha256': digest(profile),
                'execution_id': marker['execution_id'], 'source_sha256': marker['source_sha256'], 'approval_sha256': sha256(path)}
    require(marker['profile'] == profile and start['bindings'] == expected
            and all(pilot.is_sha(sha) for sha in (marker['smoke_pass_sha256'], start['isolated_smoke_sha256']))
            and (start['epoch'], start['step']) == (FIRST_EPOCH, FIRST_STEP), 'Continuation configuration or first cursor differs')


def validate_first_step(restore, step):
    j1, packet = restore['j1'], restore['first_packet']
    require((restore['next_epoch'], restore['next_step'], restore['next_batch_index']) == (FIRST_EPOCH, FIRST_STEP, 0)
            and restore['epoch_seed'] == epoch_seed(42, FIRST_EPOCH - 1, 200)
            and restore['lr'] == step['lr'] == j1['lr'] == point(FIRST_STEP, 200)['lr']
            and j1['native_batch_sha256'] == step['native_batch_sha256']
            and all(step[key] == packet[field] for key, field in FIRST_PACKET_FIELDS.items()),
            'The first actual continuation update differs from the verified E51 replay and H200 LR')


def validate_steps(original, rows, arm, done):
    require(len(rows) == NEW_UPDATES and rows[0]['step'] == FIRST_STEP and rows[-1]['step'] == LAST_STEP,
            'Continuation logical updates must be 1051–4200')
    # The old validator checks cumulative EMA/Decoder counters across the E50 boundary.
    with patch.object(pilot, 'UPDATES', LAST_STEP):
        totals = pilot.validate_steps([*original, *rows], arm)
    expected = [a + b for a, b in zip(pilot.FROZEN_CLASS_COUNTS, NEW_EXPOSURES, strict=True)]
    require(totals == expected and done['frozen_class_exposures'] == NEW_EXPOSURES,
            'Frozen E51–E200 class exposure totals differ')


def validate_checkpoint(checkpoint, directory, epoch, *, verify_binary):
    require(checkpoint['file'] == f'checkpoints/E{epoch:03}.pt' and type(checkpoint['bytes']) is int and checkpoint['bytes'] > 0,
            f'Continuation checkpoint file or size differs: E{epoch}')
    path = directory / checkpoint['file']
    sidecar = path.with_suffix('.receipt.json')
    require(sidecar.resolve(strict=True) == sidecar and pilot.read_json(sidecar) == checkpoint,
            f'Continuation checkpoint sidecar differs: E{epoch}')
    if verify_binary and (epoch in VAL_EPOCHS or path.exists()):
        pilot.validate_checkpoint(checkpoint, directory, epoch=epoch, verify_binary=True)
    else:
        pilot.validate_checkpoint(checkpoint, directory, epoch=epoch, verify_binary=False)


def validate_epochs(rows, directory, start, old_val_identity, *, verify_binary):
    require(len(rows) == LAST_EPOCH - FIRST_EPOCH + 1, 'Continuation epoch ledger is incomplete')
    evaluations, checkpoints = {}, {}
    for epoch, row in enumerate(rows, start=FIRST_EPOCH):
        require((row['epoch'], row['step']) == (epoch, epoch * pilot.BATCHES)
                and pilot.nonnegative(row['seconds']), f'Continuation epoch order or timing differs: E{epoch}')
        checkpoint = row['checkpoint']
        validate_checkpoint(checkpoint, directory, epoch, verify_binary=verify_binary)
        checkpoints[epoch] = checkpoint
        refs = pilot.val_jobs(row.get('val'))
        require(set(refs) == (set(JOBS) if epoch in VAL_EPOCHS else set()), f'Incomplete or unscheduled continuation VAL jobs: E{epoch}')
        if not refs:
            continue
        marker = directory / 'val' / f'epoch_{epoch:03}.json'
        require(pilot.read_json(marker) == {'epoch': epoch, 'checkpoint_sha256': checkpoint['sha256'], 'split': 'VAL', 'jobs': refs},
                f'Continuation VAL commit marker differs: E{epoch}')
        evaluations[epoch] = {}
        for job, ref in refs.items():
            require(ref['file'] == f'val/validation_{epoch:03}_{job}.json', f'Invalid continuation VAL reference: E{epoch}/{job}')
            document = pilot.read_json(pilot.receipt_path(directory, ref))
            metric = pilot.validate_val(document, checkpoint, epoch, job, start['bindings'])
            require(all(document['binding'][key] == value for key, value in old_val_identity.items()),
                    f'Continuation VAL membership or evaluator changed: E{epoch}/{job}')
            evaluations[epoch][job] = {'metrics': metric, 'reference': ref}
    return evaluations, checkpoints


def validate_endpoint(done, evaluations, checkpoints, old):
    endpoint = done['endpoint']
    require(endpoint['checkpoint'] == checkpoints[LAST_EPOCH]
            and pilot.val_jobs(endpoint['val']) == {job: item['reference'] for job, item in evaluations[LAST_EPOCH].items()},
            'Continuation final E200 checkpoint or VAL receipt differs')
    require(set(endpoint['best']) == set(ROLES), 'Continuation Best roles are incomplete')
    best = {}
    for role, inherited in old['done']['endpoint']['best'].items():
        epoch, fitness = pilot.best_epoch(evaluations, role)
        if (fitness, epoch) > (inherited['fitness'], inherited['epoch']):
            winner = {'epoch': epoch, 'fitness': fitness, 'checkpoint': checkpoints[epoch],
                      'val_receipt': evaluations[epoch][f'{role}_STANDARD']['reference'], 'source': 'continuation'}
            source = evaluations[epoch]
        else:
            winner = {**inherited, 'source': 'pilot'}
            source = old['evaluations'][inherited['epoch']]
        require(endpoint['best'][role] == winner, f'Official Best differs from the E5–E200 Standard fitness rule: {role}')
        best[role] = {**winner, **{mode: metric_summary(source[f'{role}_{mode}']['metrics']) for mode in pilot.MODES}}
    return best


def metric_summary(metrics):
    return {**pilot.val_metrics(metrics), 'per_class': metrics['per_class'], 'fixed_per_class': metrics['fixed_counts']['per_class']}


def load(root, arm, original_root, *, verify_binary):
    require(arm in ARMS, 'Unknown continuation arm')
    directory = (root / arm).resolve(strict=True)
    require(directory.parent == root, 'Continuation arm escaped its current root')
    start = pilot.read_json(directory / 'START.json')
    done = pilot.read_json(directory / 'DONE.json')
    validate_start_done(start, done, arm)
    validate_config(root, original_root, start)
    old = pilot.load_arm(original_root, arm, verify_binary=False)
    restore = validate_source(start, old, directory, verify_binary=verify_binary)
    steps = pilot.read_jsonl(directory / 'steps.jsonl', done['steps_sha256'])
    validate_steps(old['steps'], steps, arm, done)
    validate_first_step(restore, steps[0])
    epochs = pilot.read_jsonl(directory / 'epochs.jsonl', done['epochs_sha256'])
    evaluations, checkpoints = validate_epochs(epochs, directory, start, old['val_identity'], verify_binary=verify_binary)
    best = validate_endpoint(done, evaluations, checkpoints, old)
    return {'directory': directory, 'start': start, 'done': done, 'steps': steps, 'evaluations': evaluations,
            'checkpoints': checkpoints, 'best': best, 'original': old, 'restore': restore}


def compare_steps(a, an):
    fields = (*pilot.STEP_IDENTITIES, 'selected_class_exposures', 'class_exposures', 'active_rois', 'lr')
    for a_row, an_row in zip(a, an, strict=True):
        require(a_row['step'] == an_row['step'] and all(a_row[field] == an_row[field] for field in fields),
                f'Continuation A and AN input, ROI, replay or LR differs: step {a_row["step"]}')


def acceptance_fields(data):
    directory, start, done, original = (data[key] for key in ('directory', 'start', 'done', 'original'))
    return {'schema': 'PCSS_V04_H200_CONTINUATION_ACCEPTANCE_V1', 'status': 'PASS', 'arm': start['arm'],
            'original_e50_checkpoint_sha256': start['original_e50_checkpoint']['sha256'],
            'original_acceptance_sha256': start['original_acceptance_sha256'],
            'restore_receipt_sha256': start['restore_receipt']['sha256'],
            'start_sha256': sha256(directory / 'START.json'), 'done_sha256': sha256(directory / 'DONE.json'),
            'steps_sha256': done['steps_sha256'], 'epochs_sha256': done['epochs_sha256'],
            'started_at': start['started_at'], 'finished_at': done['finished_at'], 'first_step': FIRST_STEP,
            'last_step': LAST_STEP, 'new_updates': NEW_UPDATES, 'VAL': VAL_PASSES, 'TEST': 0, 'amp_skips': 0,
            'per_epoch_checkpoint_receipts': len(data['checkpoints']), 'retained_scheduled_checkpoints_verified': len(VAL_EPOCHS),
            'frozen_class_exposures': NEW_EXPOSURES, 'val_identity': original['val_identity'],
            'E200_LAST': {job: metric_summary(item['metrics']) for job, item in data['evaluations'][LAST_EPOCH].items()}, 'best': data['best'],
            'cross_arm_training_steps_verified': NEW_UPDATES if start['arm'] == 'pilot_an' else None}


def read_acceptance(data):
    record = pilot.read_json(data['directory'] / 'ACCEPTED.json')
    require(all(record.get(key) == value for key, value in acceptance_fields(data).items())
            and pilot.timestamp(record['accepted_at']) >= pilot.timestamp(data['done']['finished_at']),
            'Continuation acceptance record no longer matches sealed results')
    return record


def compare_arms(a, an):
    prior = read_acceptance(a)
    start_a, start_an = a['start'], an['start']
    require(start_an['prior_acceptance_sha256'] == sha256(a['directory'] / 'ACCEPTED.json')
            and pilot.timestamp(prior['accepted_at']) <= pilot.timestamp(start_an['started_at']),
            'AN continuation started before A continuation acceptance')
    require({k: v for k, v in start_a['bindings'].items() if k != 'arm_id'} ==
            {k: v for k, v in start_an['bindings'].items() if k != 'arm_id'}, 'Continuation arms use different run bindings')
    compare_steps(a['steps'], an['steps'])


def accept(root, arm, original_root, *, write=True):
    """Verify one finished continuation and seal a serial-gate receipt."""
    root, original_root = bound_roots(root, original_root)
    data = load(root, arm, original_root, verify_binary=True)
    if arm == 'pilot_an':
        compare_arms(load(root, 'pilot_a', original_root, verify_binary=False), data)
    marker = data['directory'] / 'ACCEPTED.json'
    if marker.exists():
        return read_acceptance(data)
    result = acceptance_fields(data)
    if write:
        result['accepted_at'] = datetime.now(timezone.utc).isoformat()
        write_json_exclusive(marker, result)
    return result


def summarize(root, original_root):
    """Return the existing E200 metrics, completed Bests, and joined VAL curves."""
    root, original_root = bound_roots(root, original_root)
    data = {arm: load(root, arm, original_root, verify_binary=False) for arm in ARMS}
    compare_arms(*(data[arm] for arm in ARMS))
    acceptance = {arm: read_acceptance(data[arm]) for arm in ARMS}
    curves = {arm: {epoch: {job: pilot.val_metrics(item['metrics']) for job, item in jobs.items()} for epoch, jobs in
                    {**data[arm]['original']['evaluations'], **data[arm]['evaluations']}.items()} for arm in ARMS}
    deltas = {job: pilot.delta_metrics(*(curves[arm][LAST_EPOCH][job] for arm in ARMS)) for job in JOBS}
    return {'schema': 'PCSS_V04_H200_CONTINUATION_SUMMARY_V1', 'status': 'BOTH_ARMS_ACCEPTED', 'arms': list(ARMS),
            'new_updates_per_arm': NEW_UPDATES, 'VAL_per_arm': VAL_PASSES, 'TEST': 0, 'acceptance': acceptance,
            'acceptance_sha256': {arm: sha256(data[arm]['directory'] / 'ACCEPTED.json') for arm in ARMS},
            'E200_deltas': deltas, 'VAL_E5_to_E200': curves, 'continuation_training': {arm: pilot.totals(data[arm]['steps']) for arm in ARMS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    accept_command = commands.add_parser('accept')
    accept_command.add_argument('--arm', choices=ARMS, required=True)
    accept_command.add_argument('--verify-only', action='store_true')
    summary_command = commands.add_parser('summarize')
    summary_command.add_argument('--output', type=Path)
    for command in (accept_command, summary_command):
        command.add_argument('--root', required=True, type=Path)
        command.add_argument('--original-root', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'accept':
        result = accept(args.root, args.arm, args.original_root, write=not args.verify_only)
    else:
        result = summarize(args.root, args.original_root)
        if args.output:
            write_json_exclusive(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
