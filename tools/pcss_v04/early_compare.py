"""Normalize and plot saved J1-H200 and PCSS Pilot E5–E50 VAL summaries."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from tools.exp18.common import digest, require, write_json_exclusive

from .pilot_report import AP_CLASS, CLASSES, COUNTS, JOBS, PR, VAL_EPOCHS, nonnegative


ARMS = ('j1_h200', 'pilot_a', 'pilot_an')
ARM_NAMES = dict(zip(ARMS, ('J1-H200', 'Pilot-A', 'Pilot-AN'), strict=True))
PAIRS = (('pilot_a', 'j1_h200'), ('pilot_an', 'j1_h200'), ('pilot_an', 'pilot_a'))
AP_FIELDS = {'box_map50': 'box_map50', 'box_map50_95': 'box_map', 'mask_map50': 'mask_map50', 'mask_map50_95': 'mask_map'}
OVERALL_METRICS = (*AP_FIELDS, *PR, *COUNTS)
CLASS_METRICS = (*AP_CLASS, *COUNTS)
PLOT_LABELS = dict(zip(OVERALL_METRICS, ('Box mAP50', 'Box mAP50–95', 'Mask mAP50', 'Mask mAP50–95',
                                      'Box precision', 'Box recall', 'Mask precision', 'Mask recall',
                                      'Box TP', 'Box FP', 'Box FN', 'Mask TP', 'Mask FP', 'Mask FN'), strict=True))


def source_path(j1, pilot, arm, epoch, job):
    prefix = j1 if arm == 'j1_h200' else pilot / arm / 'val'
    return prefix / f'validation_{epoch:03}_{job}.json'


def ratio(value, context):
    require(nonnegative(value) and value <= 1.0, f'Invalid recorded proportion: {context}')
    return value


def fixed_counts(values, *, gt, context):
    keys = ('gt', 'detections', *COUNTS)
    require(all(type(values[key]) is int and values[key] >= 0 for key in keys), f'Invalid count: {context}')
    require(values['gt'] == gt, f'Fixed count support differs: {context}')
    for kind in ('box', 'mask'):
        require(values[f'{kind}_tp'] + values[f'{kind}_fp'] == values['detections']
                and values[f'{kind}_tp'] + values[f'{kind}_fn'] == gt, f'Matching count inconsistency: {context}')
    return {key: values[key] for key in keys}


def ap50_value(saved, console, field, arm, context):
    if saved.get(field) is not None:
        return ratio(saved[field], context), 'structured_full_precision'
    if arm == 'j1_h200' and console.get(field) is not None:
        return ratio(console[field], context), 'native_console_3sigfigs'
    require(arm == 'j1_h200', f'Pilot AP50 must be present in its structured summary: {context}')
    return None, 'unrecorded'


def read_pass(path, arm, epoch, job, console=None):
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    publication = json.loads(raw)
    binding, metrics = publication['binding'], publication['evaluation']
    role, mode = job.split('_')
    config = metrics['configuration']
    require((binding['epoch'], binding['step'], binding['role'], binding['mode']) == (epoch, epoch * 21, role, mode),
            f'Saved role, mode or epoch differs: {path}')
    require(binding.get('split', 'VAL').upper() == 'VAL' and config['split'].upper() == 'VAL'
            and config['precision'] == 'FP32' and config.get('quantize') is None and config.get('half', False) is False,
            f'Saved split or evaluation precision differs: {path}')
    require(config['conf'] == {'STANDARD': .001, 'FIXED': .25}[mode] and config['iou'] == .70
            and config['fixed_conf'] == .25 and config['matching_iou'] == .50,
            f'Saved VAL operating point differs: {path}')
    require((metrics['images'], metrics['instances']) == (154, 296), f'Saved VAL population differs: {path}')
    if arm != 'j1_h200':
        marker = json.loads(path.with_name(f'epoch_{epoch:03}.json').read_bytes())
        receipt = marker['jobs'][job]
        require(receipt == {'file': f'val/{path.name}', 'bytes': len(raw), 'sha256': raw_sha}
                and marker['checkpoint_sha256'] == binding['checkpoint_sha256']
                and publication['evaluation_sha256'] == digest(metrics), f'Pilot publication identity differs: {path}')
    row = {'arm': arm, 'epoch': epoch, 'step': binding['step'], 'job': job, 'role': role, 'mode': mode,
           'images': metrics['images'], 'instances': metrics['instances'], 'validator_confidence': config['conf'],
           'fixed_count_confidence': config['fixed_conf'], 'fixed_count_matching_iou': config['matching_iou']}
    console = console or {}
    if console:
        provenance = console['provenance']
        require(provenance['structured_summary_sha256'] == raw_sha
                and (provenance['epoch'], provenance['role'], provenance['mode']) == (epoch, role, mode)
                and provenance['display_significant_digits'] == 3, f'Console AP50 is bound to different saved metrics: {path}')
    for column, field in AP_FIELDS.items():
        if column.endswith('50'):
            row[column], row[f'{column}_source'] = ap50_value(metrics, console, field, arm, f'{path}/{field}')
        else:
            row[column] = ratio(metrics[field], f'{path}/{field}')
    row.update({key: ratio(metrics[key], f'{path}/{key}') for key in PR})
    row.update(fixed_counts(metrics['fixed_counts']['overall'], gt=296, context=str(path)))
    row.update({'box_map50_status': 'recorded' if row['box_map50'] is not None else 'unrecorded',
                'mask_map50_status': 'recorded' if row['mask_map50'] is not None else 'unrecorded',
                'source_file': path.name, 'source_sha256': raw_sha, 'checkpoint_sha256': binding['checkpoint_sha256'],
                'evaluation_state_sha256': binding['evaluation_state_sha256'],
                'evaluator_sha256': binding['evaluator_sha256'], 'val_files_sha256': binding.get('val_files_sha256'),
                'val_files_sha256_source': 'structured_binding' if 'val_files_sha256' in binding else None})
    classes = metrics['per_class']
    fixed_by_class = metrics['fixed_counts']['per_class']
    require(tuple(item['class'] for item in classes) == tuple(item['class'] for item in fixed_by_class) == CLASSES,
            f'Seven-class order differs: {path}')
    class_rows = []
    for index, (item, fixed) in enumerate(zip(classes, fixed_by_class, strict=True)):
        require(item['id'] == fixed['id'] == index, f'Class ID differs: {path}')
        cls = {key: row[key] for key in ('arm', 'epoch', 'step', 'job', 'role', 'mode')}
        cls.update({'class_id': index, 'class': item['class'], 'support': item['support']})
        for key in AP_CLASS:
            context = f'{path}/{item["class"]}/{key}'
            if key.endswith('50'):
                cls[key], cls[f'{key}_source'] = ap50_value(item, console.get('per_class', {}).get(str(index), {}), key, arm, context)
            else:
                cls[key] = ratio(item[key], context)
        cls.update(fixed_counts(fixed, gt=item['support'], context=f'{path}/{item["class"]}'))
        cls['source_sha256'] = raw_sha
        class_rows.append(cls)
    require(all(sum(item[key] for item in class_rows) == row[key] for key in ('gt', 'detections', *COUNTS)),
            f'Class totals do not reconcile with the saved pass: {path}')
    return row, class_rows


def deltas(base, later, fields):
    output = {}
    for field in fields:
        a, b = base[field], later[field]
        change = b - a if a is not None and b is not None else None
        unit = 'delta_count' if field in COUNTS else 'delta_pp'
        output[f'{field}_{unit}'] = change * 100 if change is not None and field not in COUNTS else change
        output[f'{field}_relative_pct'] = change * 100 / a if change is not None and a else None
        if field.endswith('50'):
            output[f'{field}_reference_source'] = base[f'{field}_source']
            output[f'{field}_comparison_source'] = later[f'{field}_source']
    return output


def analyze(j1, pilot):
    overall, classes = {}, {}
    historical_bytes = (j1 / 'provenance.json').read_bytes()
    historical = json.loads(historical_bytes)
    parity = json.loads((j1 / 'pilot_parity.json').read_bytes())
    require(parity['status'] == 'PASS'
            and parity['j1_source_provenance_sha256'] == hashlib.sha256(historical_bytes).hexdigest(),
            'Frozen VAL protocol parity was not bound to these J1 sources')
    historic_receipts = {row['artifact']['file']: row for row in historical['validation']['receipts']}
    val_sha256 = parity['val_files_sha256']
    console_path = j1 / 'console_ap50.json'
    console_bytes = console_path.read_bytes() if console_path.is_file() else None
    console = json.loads(console_bytes)['records'] if console_bytes is not None else {}
    expected_names = {f'validation_{epoch:03}_{job}.json' for epoch in VAL_EPOCHS for job in JOBS}
    require(set(console).issubset(expected_names), 'Historical console AP50 contains jobs outside the scoped matrix')
    require(set(historic_receipts) == expected_names, 'Historical validation scope differs from the expected matrix')
    for epoch in VAL_EPOCHS:
        for job in JOBS:
            for arm in ARMS:
                path = source_path(j1, pilot, arm, epoch, job)
                row, class_rows = read_pass(path, arm, epoch, job, console.get(path.name) if arm == 'j1_h200' else None)
                if arm == 'j1_h200':
                    receipt = historic_receipts[path.name]
                    require(row['source_sha256'] == receipt['artifact']['sha256']
                            and all(row[field] == receipt['binding'][field] for field in (
                                'checkpoint_sha256', 'evaluation_state_sha256', 'evaluator_sha256')),
                            f'Historical metrics no longer match the audited journal: {path}')
                    row['val_files_sha256'] = val_sha256
                    row['val_files_sha256_source'] = 'frozen_protocol_parity'
                else:
                    require(row['val_files_sha256'] == val_sha256, f'Pilot VAL population hash differs: {path}')
                overall[epoch, job, arm] = row
                classes[epoch, job, arm] = class_rows
    support_sets = {tuple(row['support'] for row in class_rows) for class_rows in classes.values()}
    require(len(support_sets) == 1, 'Seven-class support differs across VAL arms or jobs')
    support = dict(zip(CLASSES, support_sets.pop(), strict=True))
    report = {'epochs': list(VAL_EPOCHS), 'arms': ARMS, 'jobs': JOBS, 'VAL_class_support': support,
              'overall_rows': len(overall), 'class_rows': sum(len(rows) for rows in classes.values()),
              'ap50_availability': {arm: {field: sum(row[field] is not None for row in overall.values() if row['arm'] == arm)
                                        for field in ('box_map50', 'mask_map50')} for arm in ARMS},
              'per_class_ap50_availability': {arm: {field: sum(row[field] is not None for key, rows in classes.items() if key[2] == arm for row in rows)
                                                  for field in ('box_ap50', 'mask_ap50')} for arm in ARMS},
              'evaluator_sha256': {arm: sorted({row['evaluator_sha256'] for row in overall.values() if row['arm'] == arm}) for arm in ARMS},
              'val_files_sha256': val_sha256,
              'j1_console_ap50_sha256': hashlib.sha256(console_bytes).hexdigest() if console_bytes is not None else None,
              'recorded_AP50_not_inferred': True,
              'train_executions': 0, 'VAL_executions': 0, 'TEST_accesses': 0}
    pair_rows, class_pair_rows = [], []
    for epoch in VAL_EPOCHS:
        for job in JOBS:
            for later, base in PAIRS:
                common = {'epoch': epoch, 'job': job, 'comparison': f'{later}_minus_{base}', 'arm': later, 'reference_arm': base}
                pair_rows.append({**common, **deltas(overall[epoch, job, base], overall[epoch, job, later], OVERALL_METRICS)})
                base_classes, later_classes = classes[epoch, job, base], classes[epoch, job, later]
                class_pair_rows.extend({**common, 'class_id': a['class_id'], 'class': a['class'], 'support': a['support'],
                                        **deltas(a, b, CLASS_METRICS)}
                                       for a, b in zip(base_classes, later_classes, strict=True))
    early_drop, early_drop_classes = [], []
    for job in JOBS:
        base, later = overall[45, job, 'pilot_a'], overall[50, job, 'pilot_a']
        early_drop.append({'arm': 'pilot_a', 'job': job, 'base_epoch': 45, 'comparison_epoch': 50,
                           **{f'{field}_e{row["epoch"]}': row[field] for row in (base, later) for field in OVERALL_METRICS},
                           **deltas(base, later, OVERALL_METRICS)})
        for a, b in zip(classes[45, job, 'pilot_a'], classes[50, job, 'pilot_a'], strict=True):
            early_drop_classes.append({'arm': 'pilot_a', 'job': job, 'class': a['class'], 'support': a['support'],
                                      **{f'{field}_e{row["epoch"]}': row[field] for row in (a, b) for field in CLASS_METRICS},
                                      **deltas(a, b, CLASS_METRICS)})
    return report, list(overall.values()), [row for rows in classes.values() for row in rows], pair_rows, class_pair_rows, early_drop, early_drop_classes


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FixedFormatter, MaxNLocator, PercentFormatter

    colors = dict(zip(ARMS, ('#34495e', '#007d9c', '#b84932'), strict=True))
    markers = dict(zip(ARMS, ('s', 'o', '^'), strict=True))
    groups = {(job, arm): [row for row in rows if row['job'] == job and row['arm'] == arm] for job in JOBS for arm in ARMS}
    limits = {}
    for key in OVERALL_METRICS:
        maximum = max(row[key] for row in rows if row[key] is not None)
        limits[key] = max(1, math.ceil(maximum * 1.07)) if key in COUNTS else max(.10, min(1., math.ceil(maximum * 22.) / 20.))
    chart_titles = ('Box / Mask AP', 'Native macro precision / recall', 'Counts at conf ≥ 0.25 and matching IoU ≥ 0.50')
    for job in JOBS:
        role, mode = job.split('_')
        fig, axs = plt.subplots(4, 4, figsize=(15.6, 12.6))
        fig.patch.set_facecolor('#ffffff')
        for axis, key in zip(axs.flat, OVERALL_METRICS, strict=False):
            for arm in ARMS:
                series = groups[job, arm]
                values = [row[key] if row[key] is not None else math.nan for row in series]
                rounded = key.endswith('50') and any(row.get(f'{key}_source') == 'native_console_3sigfigs' for row in series)
                if any(math.isfinite(value) for value in values):
                    axis.plot([row['epoch'] for row in series], values, marker=markers[arm], color=colors[arm],
                              linewidth=1.95, markersize=4.15, clip_on=False, linestyle='--' if rounded else '-')
            if key in ('box_map50', 'mask_map50'):
                j1 = groups[job, 'j1_h200']
                has_rounded = any(row[f'{key}_source'] == 'native_console_3sigfigs' for row in j1)
                has_missing = any(row[key] is None for row in j1)
                note = 'J1: rounded console data' if has_rounded else 'J1: unrecorded' if has_missing else None
                if note:
                    axis.text(.05, .91, note, transform=axis.transAxes, fontsize=9.1, color=colors['j1_h200'],
                              bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.7}, va='center')
            uses_log_counts = key in ('box_fp', 'mask_fp') and limits[key] >= 100
            suffix = '  (log above 10)' if uses_log_counts else ''
            axis.set_title(PLOT_LABELS[key] + suffix, loc='left', fontsize=11, weight='bold', pad=6.5)
            axis.set(xlim=(4, 51), ylim=(0., limits[key]), xticks=(5, 10, 20, 30, 40, 50))
            axis.grid(axis='y', color='#e5e9ee', linewidth=.75)
            axis.spines[['top', 'right']].set_visible(False)
            axis.spines[['left', 'bottom']].set_color('#a5aeba')
            if uses_log_counts:
                axis.set_yscale('symlog', linthresh=10, linscale=.75)
                ticks = [value for value in (0, 10, 100, 1000, 10000, 100000) if value <= limits[key]]
                axis.yaxis.set_major_locator(FixedLocator(ticks))
                axis.yaxis.set_major_formatter(FixedFormatter([f'{value:g}' if value < 1000 else f'{value // 1000:g}k' for value in ticks]))
            else:
                axis.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3, integer=key in COUNTS))
            if key not in COUNTS:
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
            axis.tick_params(labelsize=9, labelcolor='#364152', color='#a5aeba')
        for axis in list(axs.flat)[len(OVERALL_METRICS):]:
            axis.set_axis_off()
        confidence = {'STANDARD': '0.001', 'FIXED': '0.25'}[mode]
        fig.text(.065, .963, f'{role} {mode}  |  E5–E50', ha='left', fontsize=22, weight='bold', color='#1c2c3a')
        fig.text(.065, .933, f'VAL · 154 images · 296 instances · FP32 · Validator confidence {confidence}', fontsize=11, color='#3b4958')
        handles = [Line2D([0], [0], color=colors[a], marker=markers[a], linewidth=2, label=ARM_NAMES[a]) for a in ARMS]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.955, .950), frameon=False, fontsize=10.5, ncol=3)
        for y, heading in zip((.887, .677, .469), chart_titles, strict=True):
            fig.text(.065, y, heading, fontsize=12, weight='bold', color='#334657')
        fig.subplots_adjust(left=.065, right=.958, top=.853, bottom=.08, hspace=.70, wspace=.28)
        fig.text(.065, .039, 'Epoch  |  Markers denote recorded validation snapshots every five epochs.', fontsize=10, color='#4c5b68')
        fig.savefig(output / f'curves_{job.lower()}.png', dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--j1', type=Path, required=True, help='Exact historical E5–E50 validation summaries')
    parser.add_argument('--pilot', type=Path, required=True, help='Existing PCSS Pilot result root')
    parser.add_argument('--output', type=Path, required=True, help='New directory for tables and figures')
    args = parser.parse_args()
    report, overall, classes, pairs, class_pairs, early_drop, early_class = analyze(args.j1, args.pilot)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(args.output / 'data_checks.json', report)
    for name, rows in (('normalized_metrics.csv', overall), ('normalized_per_class.csv', classes), ('pairwise_deltas.csv', pairs),
                       ('pairwise_per_class_deltas.csv', class_pairs), ('pilot_a_e45_e50.csv', early_drop),
                       ('pilot_a_e45_e50_per_class.csv', early_class)):
        write_csv(args.output / name, rows)
    plot_curves(overall, args.output)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
