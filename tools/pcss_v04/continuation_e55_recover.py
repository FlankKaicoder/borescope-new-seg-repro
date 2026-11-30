"""Complete the single E55 VAL transport incident and continue at Update1156."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time
import traceback
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory, lease

from . import continuation_run as run
from .continuation_e55_restore import restore, verify_sources
from .continuation_report import accept, summarize


ROOT = run.BASE / 'pcss_v04_continue_h200_seed42_20261130'
ARM = 'pilot_an'
EPOCH, STEP = 55, 1155
INCIDENT_JOB = 'MASTER_STANDARD'
BEGIN = f'val/begin_{EPOCH:03d}_{INCIDENT_JOB}.json'
E55_SOURCES = {
    'CONFIG.json': 'adce4d749bc004c3dd8c7b97c85a29760b48ee20d824ef5c707580754ced9ed4',
    'pilot_an/START.json': 'b46918249c2b57f93c8819ae4732a15d513d149c0c2298fc3561a84740b665b8',
    'pilot_an/steps.jsonl': '369316c7b3446192f7251e82ff9436d31c919c1bacb3a86307a621f03809c8c7',
    'pilot_an/epochs.jsonl': '689e74eb6d7780c1a85bc06af00ef24331ce6c3e6b2bf974b26c77a012f112cb',
    'pilot_an/checkpoints/E055.receipt.json': 'd6e48da9ed640a87387c0abd965fb81c1e452345a8c3e73ba1bf33446b520a2a',
    'pilot_an/checkpoints/E055.pt': 'f5c3e5708f08a27496d91f11c7768b657f6393a97ede2d3b073a7269437bebbc',
}
INCIDENT_SOURCES = {
    'HOLD.json': '751c5b4dd9e231b9a6368654eed47f0b94e368a822fce2d8fa7f87101c713ffd',
    'worker_pilot_an.log': '6bbbf00899c11f1081110ca7aac76fd86abca1f6fe271427aa36a7fd792bc323',
    f'{ARM}/{BEGIN}': '6dd49b0f6412029fcb7edc6c52cc8b601d9769c20aaa6d714a9706f719b4b058',
}


def verify_incident(root, owned):
    for name, expected in INCIDENT_SOURCES.items():
        path = root / name
        require(path.resolve(strict=True) == path and sha256(path) == expected, 'Original VAL incident changed: ' + name)
    log = (root / 'worker_pilot_an.log').read_text(encoding='utf-8')
    # Two workers each prefetched four payloads. All eight failures occurred
    # inside serialization before the feeder could send a tensor batch.
    require(log.count('OSError: AF_UNIX path too long') == log.count('_ForkingPickler.dumps(obj)') == 8
            and '/154' in log and 'Speed:' not in log and '\n' + ARM + ' E 55 ' not in log,
            'Could not establish that no VAL data batch was delivered')
    require({p.name for p in (owned / 'val').iterdir()} == {Path(BEGIN).name},
            'A prior VAL result or additional invocation exists')
    old_path_bytes = len(os.fsencode(owned / 'runtime/tmp/pymp-12345678/listener-12345678'))
    require(old_path_bytes == 108, 'Expected the exact too-long native socket path')
    return {'classification': 'VAL_DATALOADER_AF_UNIX_PREFETCH_TRANSPORT', 'epoch': EPOCH, 'step': STEP,
            'job': INCIDENT_JOB, 'initial_workers': 2, 'prefetch_factor': 4, 'failed_prefetch_sends': 8,
            'original_socket_path_bytes': old_path_bytes, 'processed_validation_batches': 0,
            'original_val_results': 0, 'source_sha256': INCIDENT_SOURCES}


def short_scratch(owned):
    scratch = owned / 'r'
    scratch.mkdir()
    socket_path_bytes = len(os.fsencode(scratch / 'pymp-12345678/listener-12345678'))
    require(socket_path_bytes <= 107, 'Recovery AF_UNIX scratch is still too long')
    runtime = owned / 'runtime'
    for key, name in {'YOLO_CONFIG_DIR': 'ultralytics', 'XDG_CACHE_HOME': 'cache', 'TORCH_HOME': 'torch',
                      'MPLCONFIGDIR': 'matplotlib', 'TORCHINDUCTOR_CACHE_DIR': 'inductor',
                      'TRITON_CACHE_DIR': 'triton', 'CUDA_CACHE_PATH': 'cuda'}.items():
        os.environ[key] = str(runtime / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)
    return socket_path_bytes


def finish_val(evaluator, adapter, owned, saved, bindings, frozen, recovery_receipt):
    from tools.exp18.checkpoint import _tree, state_hash

    checkpoint = run.pilot_run.verify_file(owned, saved)
    expected = {**bindings, 'split': 'VAL', 'epoch': EPOCH, 'step': STEP, 'role': 'MASTER', 'mode': 'STANDARD',
                'checkpoint_sha256': saved['sha256'], 'evaluation_state_sha256': saved['role_state_sha256']['MASTER'],
                'evaluator_sha256': evaluator.evaluator_sha256,
                'val_files_sha256': frozen['val_metadata']['val_files_sha256']}
    require(run.pilot_run.json_read(owned / BEGIN) == expected
            and expected['evaluation_state_sha256'] == state_hash(_tree(adapter.model.state_dict(), native=True)),
            'E55 retry does not bind the exact original MASTER Standard request')
    retry = evaluator.output / 'retry_055_MASTER_STANDARD.json'
    evaluator._publish(retry, {'attempt': 2, 'prior_begin_sha256': sha256(owned / BEGIN), 'binding': expected,
                               'recovery_sha256': sha256(recovery_receipt), 'processed_batches_in_prior_attempt': 0})
    result = evaluator._run_pass(adapter, EPOCH, 'MASTER', 'STANDARD')
    evaluator._publish(evaluator.output / 'validation_055_MASTER_STANDARD.json', {
        'binding': expected, 'evaluator': evaluator.evaluator, 'evaluation': result,
        'evaluation_sha256': digest(result)})
    return evaluator.run_epoch(adapter, epoch=EPOCH, checkpoint_path=checkpoint,
                               role_state_sha256=saved['role_state_sha256'])


def run_remaining(root, recovery_commit):
    owned = root / ARM
    incident = verify_incident(root, owned)
    socket_path_bytes = short_scratch(owned)
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner
    from tools.exp18.checkpoint import _rng_for_safe_pickle, state_hash
    from .train_packets import _train_index

    start = run.pilot_run.json_read(owned / 'START.json')
    bindings = start['bindings']
    original_config = run.pilot_run.json_read(root / 'CONFIG.json')
    require(original_config['source_sha256'] == run._overlay_identity(), 'Original continuation implementation changed')
    frozen = run.check_base()
    accept(root, 'pilot_a', run.ORIGINAL, write=False)
    record, source = verify_sources(root, expected_hashes=E55_SOURCES)
    with (root / 'pilot_a/steps.jsonl').open(encoding='utf-8') as source_journal:
        previous = {row['step']: row for row in map(json.loads, source_journal)}
    guard = run.pilot_run.PilotIO(owned, frozen)
    assign = TaskAlignedAssigner._forward

    def cuda_tal(assigner, scores, *rest):
        require(scores.is_cuda, 'CUDA OOM: native TAL attempted CPU fallback')
        return assign(assigner, scores, *rest)

    with guard.scope(), patch.object(run.pilot_val, 'EPOCHS', run.VAL_EPOCHS), patch.object(
            TaskAlignedAssigner, '_forward', cuda_tal):
        packets = run.ContinuedPackets(owned, bindings=bindings)
        index = _train_index()
        adapter, initial = run.pilot_run.init_state(run.COCO, run.WEIGHTS)
        require(initial == source['initialization'], 'Original pinned model builder identities changed')
        restored = restore(adapter, record, source)
        del record
        cursor = packets.open_epoch(EPOCH - 1)
        for step in range(STEP - 20, STEP + 1):
            require(cursor.next_batch()['native']['step'] == step, 'E55 stored TRAIN packets differ')
        require(state_hash(_rng_for_safe_pickle(native=True)) == restored['restored_state_hashes']['RNG']
                and adapter.ema.updates == STEP, 'E55 recovery cache inspection changed training state')
        recovery = owned / 'RECOVERY_E055.json'
        write_json_exclusive(recovery, {'status': 'EXACT_E55_RECOVERY_PASS', 'commit': recovery_commit,
            'source_files_sha256': {Path(__file__).name: sha256(__file__),
                                   'continuation_e55_restore.py': sha256(Path(__file__).with_name('continuation_e55_restore.py'))},
            'at': run.pilot_run.now(), 'incident': incident, 'new_socket_path_bytes': socket_path_bytes,
            'restoration': restored, 'next_training_epoch': 56, 'next_training_step': 1156, 'replayed_optimizer_updates': 0})
        fsync_directory(owned)
        print(ARM, 'RECOVERED', STEP, 'pending E55 VAL, next TRAIN 1156', flush=True)
        evaluator = run.pilot_val.PilotValidation(output=owned / 'val', scratch=owned / 'val_runtime',
                                                 frozen=frozen, guard=guard, bindings=bindings)
        best, totals = run._best_original(ARM), list(source['selected_exposures_since_e50'])
        saved = source['checkpoint']
        last_epoch = json.loads((owned / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()[-1])
        require(last_epoch['epoch'] == 54 and last_epoch['step'] == 1134, 'Prior E54 journal boundary changed')
        pre_val_time = (owned / 'checkpoints/E055.receipt.json').stat().st_mtime - (owned / 'epochs.jsonl').stat().st_mtime
        require(pre_val_time >= 0, 'E55 runtime timestamps are inconsistent')
        clock = time.perf_counter()
        jobs = finish_val(evaluator, adapter, owned, saved, bindings, frozen, recovery)
        with (owned / 'steps.jsonl').open('a', encoding='utf-8', newline='\n') as steps, \
                (owned / 'epochs.jsonl').open('a', encoding='utf-8', newline='\n') as epochs:
            summary = {'epoch': EPOCH, 'step': STEP, 'checkpoint': saved, 'val': jobs,
                       'seconds': pre_val_time + time.perf_counter() - clock,
                       'recovery_sha256': sha256(recovery), 'time_basis': 'E54 journal to E55 checkpoint plus completed VAL'}
            run.pilot_run.read_candidate_eval(owned, jobs, saved, EPOCH, best)
            for node in best.values():
                node.setdefault('source', 'continuation')
            run.pilot_run.append_row(epochs, summary)
            packets.release_committed(cursor, summary)
            run._rotate(owned, last_epoch['checkpoint'])
            print(ARM, 'E', EPOCH, 'steps', STEP, 'VAL completed via IPC recovery', flush=True)
            transient = None
            for epoch in range(56, 201):
                clock = time.perf_counter()
                run._enter_epoch(adapter, epoch)
                cursor = packets.open_epoch(epoch - 1)
                for offset in range(21):
                    step = (epoch - 1) * 21 + offset + 1
                    adapted, selected, _ = run._adapt(cursor, index, step)
                    row = run.pilot_run.train_step(adapter, adapted, step, ARM, selected, previous[step])
                    totals = [a + b for a, b in zip(totals, selected, strict=True)]
                    run.pilot_run.append_row(steps, row)
                    del adapted
                saved = run.pilot_run.checkpoint(owned, adapter, bindings, epoch, step)
                summary = {'epoch': epoch, 'step': step, 'checkpoint': saved}
                if epoch in run.VAL_EPOCHS:
                    jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=run.pilot_run.verify_file(owned, saved),
                                               role_state_sha256=saved['role_state_sha256'])
                    require(set(jobs) == set(run.JOBS), 'Recovered continuation VAL jobs differ')
                    summary['val'] = jobs
                    run.pilot_run.read_candidate_eval(owned, jobs, saved, epoch, best)
                    for node in best.values():
                        node.setdefault('source', 'continuation')
                summary['seconds'] = time.perf_counter() - clock
                run.pilot_run.append_row(epochs, summary)
                packets.release_committed(cursor, summary)
                run._rotate(owned, transient)
                transient = None if epoch in run.VAL_EPOCHS else saved
                print(ARM, 'E', epoch, 'steps', step, 'seconds', round(summary['seconds'], 2), 'VAL', 'val' in summary,
                      'AMP Skip', row['amp_skips'], 'reserved bytes', row['peak_reserved_bytes'], flush=True)
        require(step == 4200 and totals == run.FROZEN_COUNTS and adapter.ema.updates == 4200
                and not guard.cpu.events['blocked_TEST'] and not guard.train.events['blocked_TEST'],
                'Recovered formal endpoint, exposure or dataset guard differs')
        from datetime import datetime

        finished = datetime.now().astimezone()
        started = datetime.fromisoformat(start['started_at'])
        write_json_exclusive(owned / 'DONE.json', {'arm': ARM, 'status': 'TRAIN_COMPLETE', 'new_updates': 3150,
            'effective_updates': step, 'val_passes': 120, 'TEST': 0, 'amp_skips': 0, 'started_at': start['started_at'],
            'finished_at': finished.isoformat(), 'seconds': (finished - started).total_seconds(),
            'steps_sha256': sha256(owned / 'steps.jsonl'), 'epochs_sha256': sha256(owned / 'epochs.jsonl'),
            'frozen_class_exposures': totals, 'recovery_sha256': sha256(recovery),
            'endpoint': {'checkpoint': saved, 'val': jobs, 'best': best}})
        fsync_directory(owned)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--recovery-commit', required=True)
    options = cli.parse_args()
    root = options.root
    require(root == ROOT and root.resolve(strict=True) == root and re.fullmatch(r'[a-f0-9]{40}', options.recovery_commit),
            'Recovery is scoped to the specific E55 IPC incident')
    with lease(root, create=False):
        require(not any((root / name).exists() for name in ('COMPLETE.json', 'RECOVERY_HOLD.json', f'{ARM}/RECOVERY_E055.json')),
                'A recovery attempt or completion already exists')
        try:
            run_remaining(root, options.recovery_commit)
            accept(root, ARM, run.ORIGINAL)
            print(ARM, 'ACCEPTED', run.pilot_run.now(), flush=True)
            write_json_exclusive(root / 'SUMMARY.json', summarize(root, run.ORIGINAL))
            write_json_exclusive(root / 'COMPLETE.json', {'status': 'ACCEPTED_TWO_SERIAL_E200_ARMS', 'arms': list(run.ARMS),
                'VAL': 240, 'TEST': 0, 'finished_at': run.pilot_run.now(), 'new_updates': 6300,
                'summary_sha256': sha256(root / 'SUMMARY.json'), 'prior_hold_sha256': INCIDENT_SOURCES['HOLD.json'],
                'recovery_sha256': sha256(root / ARM / 'RECOVERY_E055.json'),
                'acceptance_sha256': {arm: sha256(root / arm / 'ACCEPTED.json') for arm in run.ARMS}})
            fsync_directory(root)
        except BaseException:
            write_json_exclusive(root / 'RECOVERY_HOLD.json', {'arm': ARM, 'at': run.pilot_run.now(),
                                                              'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
