"""Run the two authorized PCSS H200 continuations from the original E50 boundary."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from uuid import uuid4
import warnings

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import epoch_seed, point
from tools.exp18.storage_journal import fsync_directory, lease

from . import pilot_run, pilot_val
from .continuation_packets import ContinuedPackets, reference
from .continuation_restore import restore_adapter, verify_sources


BASE = Path('/root/autodl-tmp')
ORIGINAL = BASE / 'pcss_v04_pilot_seed42_20261130'
CONTROL = BASE / 'pcss_v04_pilot_control_20261130'
LEGACY = CONTROL / 'code'
REPORT_REPAIR = CONTROL / 'report_repair'
REPORT_REPAIR_SHA = 'e949d1f31bf611cf2d1b44341be6de052362f9e0b86eb0440c4b2969540a793d'
LEGACY_COMMIT = '8b90519ff7f0fc7281bc71ffb21eab8c614fd97d'
LEGACY_ARCHIVE_SHA = 'a8a00d85e4e2db97e2fe1e64e490de58f33ad3416f67e0b49c92726d93d3c92c'
LEGACY_SOURCE_SHA = 'ebca2dde6d8f3668809482699ddbc104656e308c033878be5fd3534f5bc5de2f'
HISTORICAL = BASE / 'borescope-exp18-formal-41e09fe'
J1_JOURNAL = BASE / 'exp18_gpu_engineering_v2/formal_h200_seed42/j1/journal.jsonl'
J1_JOURNAL_SHA = '2e803e74aeeb6f114a30414ef415ad230f8171f13207f2b7ba33613666ff4fe6'
COCO = BASE / 'borescope-new-seg-repro/weights/yolo11n-seg.pt'
WEIGHTS = LEGACY / 'results/pcss_v04/class_weights_20261129/weights.json'
WEIGHTS_SHA = '81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe'
ARMS, JOBS = pilot_run.ARMS, pilot_run.VAL_JOBS
VAL_EPOCHS = tuple(range(55, 201, 5))
FROZEN_COUNTS = [1271, 2210, 3973, 3577, 1603, 4160]
PROFILE = {**pilot_run.FROZEN_PROFILE, 'schema': 'PCSS_V04_E50_H200_CONTINUATION_V1',
           'start_epoch': 51, 'end_epoch': 200, 'start_step': 1051, 'end_step': 4200,
           'epochs_per_arm': 150, 'new_updates_per_arm': 3150, 'val_epochs': list(VAL_EPOCHS),
           'formal_h200_authorized': True, 'retained_checkpoints': 'each scheduled VAL boundary plus rolling recovery'}


def _overlay_identity():
    package = Path(__file__).resolve().parent
    files = ('continuation_packets.py', 'continuation_report.py', 'continuation_restore.py', 'continuation_run.py')
    return digest({name: sha256(package / name) for name in files})


def check_base():
    from tools.exp18 import formal_v2
    from . import pilot_report

    modules = LEGACY / 'tools/pcss_v04'
    source = digest({p.name: sha256(p) for p in sorted(modules.glob('*.py'))})
    require(source == LEGACY_SOURCE_SHA
            and sha256(CONTROL / f'pilot-{LEGACY_COMMIT}.tar') == LEGACY_ARCHIVE_SHA
            and pilot_run.json_read(ORIGINAL / 'CONFIG.json')['source_sha256'] == source
            and all(Path(m.__file__).resolve().parent == modules for m in (pilot_run, pilot_val))
            and Path(pilot_report.__file__).resolve().is_relative_to(REPORT_REPAIR)
            and sha256(pilot_report.__file__) == REPORT_REPAIR_SHA
            and sha256(WEIGHTS) == WEIGHTS_SHA, 'Original PCSS deployment or frozen class weighting changed')
    require(Path(formal_v2.__file__).resolve().is_relative_to(HISTORICAL)
            and subprocess.check_output(['git', '-C', str(HISTORICAL), 'rev-parse', 'HEAD'], text=True).strip()
            == pilot_run.HISTORICAL_COMMIT
            and not subprocess.check_output(['git', '-C', str(HISTORICAL), 'status', '--porcelain', '-uno'], text=True),
            'Original EXP18 runtime commit or tracked files changed')
    return formal_v2.collect_plan(HISTORICAL)[0]['VAL']


def _j1_update():
    require(sha256(J1_JOURNAL) == J1_JOURNAL_SHA, 'J1-H200 original Journal SHA changed')
    with J1_JOURNAL.open(encoding='utf-8') as journal:
        rows = [json.loads(line) for line in journal]
    matches = [row for row in rows if row['event'] == 'UPDATE_EXECUTED' and row['fields']['step'] == 1051]
    require(len(matches) == 1, 'Expected a unique J1-H200 executed update 1051')
    row = matches[0]
    evidence = row['fields']['evidence']
    require(row['identity']['arm_id'] == 'j1' and evidence['epoch'] == 51 and evidence['global_update'] == 1051
            and evidence['batch_position'] == 1 and evidence['amp_skips'] == 0
            and evidence['lr'] == point(1051, 200)['lr'], 'J1-H200 executed LR or first batch differs')
    return {'journal_sha256': J1_JOURNAL_SHA, 'record_sha256': row['sha256'], 'lr': evidence['lr'],
            'native_batch_sha256': evidence['A_sha256'], 'ordered_sources_sha256': evidence['images_sha256']}


def _enter_epoch(adapter, epoch):
    adapter.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        adapter.scheduler.step()
    lr = point((epoch - 1) * 21 + 1, 200)['lr']
    require(adapter.scheduler.last_epoch == epoch - 1 and adapter.scheduler.get_last_lr() == lr
            and [group['lr'] for group in adapter.optimizer.param_groups] == lr,
            f'Restored scheduler or optimizer LR differs at E{epoch}')
    return lr


def _adapt(cursor, index, step):
    from .train_packets import adapt_prepared

    prepared = cursor.next_batch()
    adapted = adapt_prepared(prepared['prepared'], index=index)
    evidence = adapted['evidence']
    require(prepared['native']['step'] == step
            and evidence['native_batch_sha256'] == prepared['native']['augmented_tensors_sha256']
            and evidence['matching_sha256'] == prepared['matching_sha256']
            and prepared['frozen_exposure_by_class']['5'] == 0, 'Restored TRAIN or matching identity differs')
    selected = [prepared['frozen_exposure_by_class'][str(c)] for c in (0, 1, 2, 3, 4, 6)]
    return adapted, selected, prepared['native']


def _restored_first_input(arm, adapter, source, first, native, j1):
    from tools.exp18.checkpoint import _rng_for_safe_pickle, state_hash

    epoch = reference(50)
    sealed = epoch[0]
    require(native == sealed['native'] and native['augmented_tensors_sha256'] == j1['native_batch_sha256'],
            'Update1051 packet differs from J1-H200')
    lr = _enter_epoch(adapter, 51)
    require(lr == j1['lr'], 'Update1051 LR differs from executed J1-H200')
    require(state_hash(_rng_for_safe_pickle(native=True)) == source['restored_state_hashes']['RNG'],
            'First TRAIN packet staging changed the restored RNG')
    return {**source, 'arm': arm, 'next_epoch': 51,
            'next_step': 1051, 'next_batch_index': 0, 'epoch_seed': epoch_seed(42, 50, 200), 'lr': lr,
            'frozen_e51_sha256': digest(epoch), 'ordered_replay_trace_sha256': digest(sealed['traces']),
            'frozen_normal_replay_sha256': digest(sealed['N_replay']), 'first_packet': first['evidence'], 'j1': j1}


def smoke(root, frozen):
    import torch
    from .train_packets import _train_index

    require(root.resolve() == root and root.is_relative_to(Path('/tmp')) and not root.exists(),
            'Restoration smoke requires a new isolated /tmp directory')
    root.mkdir()
    j1 = _j1_update()
    records = {arm: verify_sources(ORIGINAL, arm) for arm in ARMS}
    outputs = {}
    for arm, (record, source) in records.items():
        owned = root / arm
        owned.mkdir()
        copy = owned / 'E050.pt'
        shutil.copyfile(ORIGINAL / arm / 'checkpoints/E050.pt', copy)
        require(sha256(copy) == source['checkpoint']['sha256'], 'Isolated E50 copy SHA mismatch')
        copied = torch.load(copy, map_location='cpu', weights_only=True)
        del record
        pilot_run.set_scratch(owned)
        guard = pilot_run.PilotIO(owned, frozen)
        with guard.scope():
            adapter, initial = pilot_run.init_state(COCO, WEIGHTS)
            require(initial == source['initialization'], 'Pinned Pilot builder identities changed')
            state = restore_adapter(adapter, copied, source_evidence=source)
            if arm == ARMS[0]:
                cursor = ContinuedPackets(owned, bindings={'arm_id': arm, 'phase': 'isolated_restore_smoke'}).open_epoch(50)
                first, _, native = _adapt(cursor, _train_index(), 1051)
            evidence = _restored_first_input(arm, adapter, state, first, native, j1)
            require(adapter.ema.updates == 1050 and adapter.ema.head_active_updates == 975,
                    'Isolated smoke changed the effective update position')
            output = owned / 'RESTORE_SMOKE.json'
            write_json_exclusive(output, {'mode': 'isolated_copy', 'optimizer_updates': 0, 'VAL': 0, 'TEST': 0,
                                          'evidence': evidence, 'copy_sha256': sha256(copy)})
            outputs[arm] = pilot_run.receipt(root, output)
        del adapter, copied
        gc.collect()
        torch.cuda.empty_cache()
    write_json_exclusive(root / 'SMOKE_PASS.json', {'status': 'PASS_TWO_EXACT_E50_RESTORES', 'arms': outputs,
                                                    'source_overlay_sha256': _overlay_identity(), 'at': pilot_run.now()})


def _archive_smoke(scratch, destination):
    marker = pilot_run.json_read(scratch / 'SMOKE_PASS.json')
    require(marker['status'] == 'PASS_TWO_EXACT_E50_RESTORES' and set(marker['arms']) == set(ARMS)
            and marker['source_overlay_sha256'] == _overlay_identity(), 'Both isolated exact restores must pass')
    destination.mkdir()
    for arm, receipt in marker['arms'].items():
        (destination / arm).mkdir()
        original = pilot_run.verify_file(scratch, receipt)
        stored = destination / receipt['file']
        with stored.open('xb') as output:
            output.write(original.read_bytes())
            output.flush()
            os.fsync(output.fileno())
        pilot_run.verify_file(destination, receipt)
        fsync_directory(stored.parent)
    write_json_exclusive(destination / 'SMOKE_PASS.json', marker)
    require(sha256(destination / 'SMOKE_PASS.json') == sha256(scratch / 'SMOKE_PASS.json'),
            'Isolated smoke marker archive changed bytes')
    fsync_directory(destination)


def _best_original(arm):
    endpoint = pilot_run.json_read(ORIGINAL / arm / 'DONE.json')['endpoint']
    return {role: {**node, 'source': 'pilot'} for role, node in endpoint['best'].items()}


def _rotate(owned, previous):
    if previous is None:
        return
    path = pilot_run.verify_file(owned, previous)
    require(path.parent == owned / 'checkpoints' and previous['epoch'] not in VAL_EPOCHS,
            'Recovery retention escaped its own transient Checkpoint')
    path.unlink()
    fsync_directory(path.parent)


def worker(root, smoke_root, arm):
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner
    from .train_packets import _train_index

    marker = pilot_run.json_read(root / 'CONFIG.json')
    require(marker['profile'] == PROFILE and marker['source_sha256'] == _overlay_identity()
            and marker['smoke_pass_sha256'] == sha256(smoke_root / 'SMOKE_PASS.json'), 'Continuation binding changed')
    smoke_marker = pilot_run.json_read(smoke_root / 'SMOKE_PASS.json')
    smoke_arm = pilot_run.json_read(pilot_run.verify_file(smoke_root, smoke_marker['arms'][arm]))
    frozen = check_base()
    j1 = _j1_update()
    record, source = verify_sources(ORIGINAL, arm)
    prior, previous = None, None
    if arm == 'pilot_an':
        from .continuation_report import accept

        accept(root, 'pilot_a', ORIGINAL, write=False)
        prior = sha256(root / 'pilot_a/ACCEPTED.json')
        with (root / 'pilot_a/steps.jsonl').open(encoding='utf-8') as stream:
            previous = {row['step']: row for row in map(json.loads, stream)}
    owned = root / arm
    owned.mkdir()
    (owned / 'checkpoints').mkdir()
    pilot_run.set_scratch(owned)
    started, clock = pilot_run.now(), time.perf_counter()
    bindings = {'arm_id': arm, 'code_commit': marker['code_commit'], 'config_sha256': digest(PROFILE),
                'execution_id': marker['execution_id'], 'source_sha256': marker['source_sha256'],
                'approval_sha256': sha256(root / 'CONFIG.json')}
    guard = pilot_run.PilotIO(owned, frozen)
    assign = TaskAlignedAssigner._forward

    def cuda_tal(assigner, scores, *rest):
        require(scores.is_cuda, 'CUDA OOM: native TAL attempted CPU fallback')
        return assign(assigner, scores, *rest)

    with guard.scope(), patch.object(pilot_val, 'EPOCHS', VAL_EPOCHS), patch.object(TaskAlignedAssigner, '_forward', cuda_tal):
        packets = ContinuedPackets(owned, bindings=bindings)
        index = _train_index()
        adapter, initial = pilot_run.init_state(COCO, WEIGHTS)
        require(initial == source['initialization'], 'Pinned Pilot builder identities changed')
        state = restore_adapter(adapter, record, source_evidence=source)
        del record
        cursor = packets.open_epoch(50)
        first, first_selected, native = _adapt(cursor, index, 1051)
        restored = _restored_first_input(arm, adapter, state, first, native, j1)
        require(digest(restored) == digest(smoke_arm['evidence']), 'Formal restoration differs from its isolated smoke')
        restore_path = owned / 'RESTORE.json'
        write_json_exclusive(restore_path, restored)
        original_done = pilot_run.json_read(ORIGINAL / arm / 'DONE.json')
        write_json_exclusive(owned / 'START.json', {
            'arm': arm, 'started_at': started, 'bindings': bindings, 'epoch': 51, 'step': 1051,
            'original_e50_checkpoint': original_done['endpoint']['checkpoint'],
            'original_acceptance_sha256': sha256(ORIGINAL / arm / 'ACCEPTED.json'),
            'prior_acceptance_sha256': prior, 'restore_receipt': pilot_run.receipt(owned, restore_path),
            'isolated_smoke_sha256': smoke_marker['arms'][arm]['sha256']})
        print(arm, 'RESTORED', 1051, restored['lr'], flush=True)
        evaluator = pilot_val.PilotValidation(output=owned / 'val', scratch=owned / 'val_runtime',
                                               frozen=frozen, guard=guard, bindings=bindings)
        best, transient, totals = _best_original(arm), None, [0] * 6
        with (owned / 'steps.jsonl').open('x', encoding='utf-8', newline='\n') as steps, \
                (owned / 'epochs.jsonl').open('x', encoding='utf-8', newline='\n') as epochs:
            for epoch in range(51, 201):
                epoch_clock = time.perf_counter()
                if epoch != 51:
                    _enter_epoch(adapter, epoch)
                    cursor = packets.open_epoch(epoch - 1)
                for offset in range(21):
                    step = (epoch - 1) * 21 + offset + 1
                    if step == 1051:
                        adapted, selected = first, first_selected
                        del first, first_selected
                    else:
                        adapted, selected, _ = _adapt(cursor, index, step)
                    row = pilot_run.train_step(adapter, adapted, step, arm, selected,
                                               previous[step] if previous is not None else None)
                    totals = [a + b for a, b in zip(totals, selected, strict=True)]
                    pilot_run.append_row(steps, row)
                    del adapted
                saved = pilot_run.checkpoint(owned, adapter, bindings, epoch, step)
                summary = {'epoch': epoch, 'step': step, 'checkpoint': saved}
                if epoch in VAL_EPOCHS:
                    jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=pilot_run.verify_file(owned, saved),
                                               role_state_sha256=saved['role_state_sha256'])
                    require(set(jobs) == set(JOBS), 'Continuation formal VAL job set differs')
                    summary['val'] = jobs
                    pilot_run.read_candidate_eval(owned, jobs, saved, epoch, best)
                    for node in best.values():
                        node.setdefault('source', 'continuation')
                summary['seconds'] = time.perf_counter() - epoch_clock
                pilot_run.append_row(epochs, summary)
                packets.release_committed(cursor, summary)
                _rotate(owned, transient)
                transient = None if epoch in VAL_EPOCHS else saved
                print(arm, 'E', epoch, 'steps', step, 'seconds', round(summary['seconds'], 2), 'VAL', 'val' in summary,
                      'AMP Skip', row['amp_skips'], 'reserved bytes', row['peak_reserved_bytes'], flush=True)
        require(step == 4200 and totals == FROZEN_COUNTS and adapter.ema.updates == 4200
                and not guard.cpu.events['blocked_TEST'] and not guard.train.events['blocked_TEST'],
                'Final exposure, optimizer or dataset guard differs')
        write_json_exclusive(owned / 'DONE.json', {'arm': arm, 'status': 'TRAIN_COMPLETE', 'new_updates': 3150,
            'effective_updates': step, 'val_passes': 120, 'TEST': 0, 'amp_skips': 0, 'started_at': started,
            'finished_at': pilot_run.now(), 'seconds': time.perf_counter() - clock,
            'steps_sha256': sha256(owned / 'steps.jsonl'), 'epochs_sha256': sha256(owned / 'epochs.jsonl'),
            'frozen_class_exposures': totals, 'endpoint': {'checkpoint': saved, 'val': jobs, 'best': best}})
        fsync_directory(owned)


def supervise(root, smoke_root, commit):
    require(root.resolve() == root and root.parent == BASE and not root.exists()
            and re.fullmatch(r'pcss_v04_continue_h200_[a-z0-9_]+', root.name)
            and len(os.fsencode(root / 'pilot_an/ipc_000000000000')) < 83, 'Use an independent, IPC-safe output directory')
    require(re.fullmatch(r'[a-f0-9]{40}', commit), 'An immutable continuation commit is required')
    require(shutil.disk_usage(BASE).free >= 11 * (1 << 30) + (1 << 28), 'H200 persistent storage envelope is unavailable')
    root.mkdir()
    arm = None
    from .continuation_report import accept, summarize

    with lease(root, create=True):
        try:
            frozen = check_base()
            smoke(smoke_root, frozen)
            archived_smoke = root / 'recovery_smoke'
            _archive_smoke(smoke_root, archived_smoke)
            write_json_exclusive(root / 'CONFIG.json', {'profile': PROFILE, 'started_at': pilot_run.now(),
                'code_commit': commit, 'source_sha256': _overlay_identity(), 'execution_id': uuid4().hex,
                'smoke_pass_sha256': sha256(archived_smoke / 'SMOKE_PASS.json')})
            for arm in ARMS:
                log = root / f'worker_{arm}.log'
                with log.open('xb') as stream:
                    result = subprocess.run([sys.executable, '-B', '-u', '-m', __spec__.name, 'worker',
                        '--root', str(root), '--smoke-root', str(archived_smoke), '--arm', arm], stdout=stream,
                        stderr=subprocess.STDOUT, check=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                require(result.returncode == 0, f'{arm} worker failed. See {log}')
                accept(root, arm, ORIGINAL)
                print(arm, 'ACCEPTED', pilot_run.now(), flush=True)
            arm = None
            write_json_exclusive(root / 'SUMMARY.json', summarize(root, ORIGINAL))
            write_json_exclusive(root / 'COMPLETE.json', {'status': 'ACCEPTED_TWO_SERIAL_E200_ARMS',
                'arms': list(ARMS), 'new_updates': 6300, 'VAL': 240, 'TEST': 0, 'finished_at': pilot_run.now(),
                'summary_sha256': sha256(root / 'SUMMARY.json'),
                'acceptance_sha256': {arm: sha256(root / arm / 'ACCEPTED.json') for arm in ARMS}})
        except BaseException:
            write_json_exclusive(root / 'HOLD.json', {'arm': arm, 'at': pilot_run.now(),
                                                      'traceback': traceback.format_exc()})
            raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('supervise', 'worker'))
    cli.add_argument('--root', required=True, type=Path)
    cli.add_argument('--smoke-root', required=True, type=Path)
    cli.add_argument('--code-commit')
    cli.add_argument('--arm', choices=ARMS)
    options = cli.parse_args()
    if options.command == 'supervise':
        supervise(options.root, options.smoke_root, options.code_commit)
    else:
        worker(options.root, options.smoke_root, options.arm)


if __name__ == '__main__':
    main()
