"""Compute the PCSS candidate weights from the sealed EXP18 TRAIN pair exposure ledger."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ANCHOR = Path('results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv')
RECEIPT = ANCHOR.with_name('coverage_receipt.json')
POPULATION = Path('results/exp18_cpu/full_replay_20261128/coverage/population_by_class.csv')
CLASSES = ('Burn', 'Crack', 'Dent', 'Material missing', 'Tears', 'corrosion')
EXP18_CLASS_IDS = (0, 1, 2, 3, 4, 6)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def weights(repo, observed_exposures=None):
    anchor = (repo / ANCHOR).read_bytes()
    coverage = (repo / RECEIPT).read_bytes()
    population = (repo / POPULATION).read_bytes()
    receipt = json.loads(coverage)
    expected = receipt['csv_sha256'][ANCHOR.name]
    if fingerprint(anchor) != expected:
        raise ValueError('Pair exposure ledger SHA differs from the sealed receipt')

    all_rows = read_csv(anchor)
    if len(all_rows) != receipt['anchor_rows'] or len({r['polygon_id'] for r in all_rows}) != len(all_rows):
        raise ValueError('Source ledger must contain one row per frozen candidate anchor')
    retained = [r for r in all_rows if int(r['aux_exposures']) > 0]
    counts, polygons = Counter(), Counter()
    labels = dict(zip(EXP18_CLASS_IDS, CLASSES, strict=True))
    for row in retained:
        name = row['class']
        if row['arm'] != 'a1_shuffled' or labels.get(int(row['class_id'])) != name:
            raise ValueError('Unexpected arm or class in the recorded common exposure ledger')
        counts[name] += int(row['aux_exposures'])
        polygons[name] += 1

    historical_rows = [r for r in read_csv(population) if r['population'] == 'S' and r['scope'] == 'ALL_AUDITED_STEPS']
    historical_exposures = {r['class']:int(r['exposures']) for r in historical_rows if r['class'] in labels.values()}
    historical_polygons = {r['class']:int(r['unique_polygons']) for r in historical_rows if r['class'] in labels.values()}
    total = sum(counts.values())
    if len(retained) != 497 or total != receipt['S'] or total != 22437 or polygons != historical_polygons or counts != historical_exposures:
        raise ValueError('497 paired anchors or class exposures do not match the independent S aggregate')

    formal = None
    if observed_exposures is not None:
        data = observed_exposures.read_bytes()
        for arm in ('a1_true', 'a1_shuffled'):
            observed_rows = [r for r in read_csv(data) if r['arm'] == arm and r['granularity'] == 'epoch']
            if len(observed_rows) != 200*7 or len({(r['start_epoch'], r['class_id']) for r in observed_rows}) != len(observed_rows):
                raise ValueError(f'Expected 200 epochs × 7 native classes in the completed {arm} summary')
            observed_counts = Counter()
            for row in observed_rows:
                observed_counts[row['class']] += int(row['exposures'])
            if observed_counts != counts:
                raise ValueError(f'Formal TRAIN exposure totals for {arm} differ from the frozen shared ledger')
        formal = {'source_file':observed_exposures.name, 'sha256':fingerprint(data),
                  'arms_crosschecked':['a1_true','a1_shuffled'], 'epochs_per_arm':200,
                  'same_exposure_totals_in_both_arms':True}

    probabilities = {name:counts[name]/total for name in CLASSES}
    normalizer = math.fsum(p / math.sqrt(p) for p in probabilities.values())
    by_class = {name:(1/math.sqrt(probabilities[name]))/normalizer for name in CLASSES}
    expected_weight = math.fsum(probabilities[name]*by_class[name] for name in CLASSES)
    if not math.isclose(expected_weight, 1, rel_tol=0, abs_tol=1e-14):
        raise ValueError('Expected weight should be one under the sealed pair frequency distribution')
    return {'schema':'pcss_v04_train_exposure_weights_v1', 'status':'candidate_preparation',
            'basis':'observed common S anchor exposures in one EXP18 arm; do not sum both arms',
            'formula':'p_c = count_c / sum(count); w_c = (1/sqrt(p_c)) / sum(p_i/sqrt(p_i))',
            'reduction':'mean(w_c * instance_loss) over valid paired instances, count denominator',
            'decoder_classes':['Background',*CLASSES], 'exp18_class_ids':list(EXP18_CLASS_IDS),
            'weights_by_decoder_index':[0.0,*[by_class[name] for name in CLASSES]],
            'background_weight_slot':'placeholder; weight selected by target instance foreground class only',
            'weights_by_class':by_class, 'pair_exposures_by_class':dict(counts),
            'unique_paired_polygons_by_class':dict(polygons), 'p_by_class':probabilities,
            'total_unique_paired_polygons':len(retained), 'total_paired_exposures':total,
            'expected_weight':expected_weight, 'formal_train_summary_crosscheck':formal,
            'inputs':{str(path.as_posix()):fingerprint(data) for path,data in ((ANCHOR,anchor),(RECEIPT,coverage),(POPULATION,population))},
            'VAL_accesses':0, 'TEST_accesses':0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--observed-exposures', type=Path, help='optional completed RUN TRAIN epoch exposure CSV for cross-check')
    args = parser.parse_args()
    table = weights(REPO, args.observed_exposures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(table, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status':table['status'], 'exposures':table['total_paired_exposures'],
                      'expected_weight':table['expected_weight'], 'weights':table['weights_by_class']}))


if __name__ == '__main__':
    main()
