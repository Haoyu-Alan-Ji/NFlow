"""Verify the released GPU tables and reconstruct the 16 confirmation rows."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from . import GPU_RUN


ROOT = Path(__file__).resolve().parents[3] / 'results/bnn/u_init'


def build():
    folder = ROOT / GPU_RUN
    receipt = json.loads((ROOT / 'gpu_receipt.json').read_text(encoding='utf8'))
    if (receipt['run_id'] != GPU_RUN or not receipt['recomputed'] or
            len(receipt['files']) != 26 or receipt['fits'] != 2075):
        raise ValueError('GPU receipt mismatch')
    for name, digest in receipt['files'].items():
        if Path(name).name != name or hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Archive mismatch: {name}')

    def rows(name):
        with (folder / name).open(encoding='utf8', newline='') as f:
            yield from (r for r in csv.DictReader(f) if r['cohort'] == 'confirm')

    groups = defaultdict(lambda: defaultdict(list))
    for r in rows('runs.csv'):
        if r['scorable'] != 'True' or int(r['steps']) != 2000 or r['numeric_failure']:
            raise ValueError('This GPU batch requires complete confirmation data')
        groups[r['name']][int(r['data_seed'])].append(r)
    ref = {(r['name'], int(r['data_seed']), r['mode']): int(r['r']) for r in rows('winners.csv')}
    overview = {(r['name'], r['mode']): r for r in rows('overview.csv')}
    if len(groups) != 16 or len(ref) != 320 or len(overview) != 64:
        raise ValueError('Incomplete confirmation grid')

    def select(starts):
        return min(starts, key=lambda x: (float(x['mse_a']), int(x['r'])))

    def success(r):
        return r['corrected'] == 'True'

    output = io.StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(['configuration', 'single_success_of_100', 'first5_success_of_10',
                     'all_five_subsets_success_rate', 'any_success_of_10', 'best10_success_of_10',
                     'missed_by_a', 'rescued_vs_first5', 'lost_vs_first5', 'first5_r2', 'best10_r2',
                     'best10_mean_fp', 'best10_tail_recall', 'best10_any_tail_pair_of_10',
                     'best10_c_h', 'additional_fit_seconds_per_dataset'])
    for name in sorted(groups, key=lambda n: (not n.startswith('U'), n.startswith('20x20'), n)):
        if set(groups[name]) != set(range(8200, 8300, 10)):
            raise ValueError(name)
        single, five, ten, subsets, extra = [], [], [], [], []
        any_success = 0
        for seed, items in groups[name].items():
            starts = sorted(items, key=lambda x: int(x['r']))
            if [int(x['r']) for x in starts] != list(range(10)):
                raise ValueError((name, seed))
            single.extend(starts)
            five.append(select(starts[:5]))
            ten.append(select(starts))
            any_success += any(map(success, starts))
            subsets.extend(select(s) for s in combinations(starts, 5))
            extra.append(sum(float(x['attempt_s']) for x in starts[5:]))
            for mode, winner in [('first5', five[-1]), ('best10', ten[-1])]:
                if int(winner['r']) != ref.pop((name, seed, mode)):
                    raise ValueError((name, seed, mode))
        for mode, selected in [('single', single), ('first5', five), ('enum5', subsets), ('best10', ten)]:
            original = overview[name, mode]
            for field, value in [('r2', mean(float(x['r2']) for x in selected)),
                                 ('corrected_rate', mean(map(success, selected)))]:
                if not math.isclose(float(original[field]), value, abs_tol=1e-10):
                    raise ValueError((name, mode, field))
        rescued = sum(not success(a) and success(b) for a, b in zip(five, ten))
        lost = sum(success(a) and not success(b) for a, b in zip(five, ten))
        hits = sum(map(success, ten))
        metrics = [mean(float(x[k]) for x in s) for s,k in
                   [(five, 'r2'), (ten, 'r2'), (ten, 'fp'), (ten, 'recall6')]]
        writer.writerow([name, sum(map(success, single)), sum(map(success, five)),
                         round(mean(map(success, subsets)), 8), any_success, hits, any_success - hits,
                         rescued, lost, *(round(v, 8) for v in metrics),
                         sum(x['any_pair'] == 'True' for x in ten),
                         round(mean(float(x['c_h']) for x in ten), 8), round(mean(extra), 3)])
    return output.getvalue().encode('utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='write the derived CSV after verification')
    target = ROOT / 'gpu_summary.csv'
    args = parser.parse_args()
    data = build()
    if args.write:
        target.write_bytes(data)
    if target.read_bytes() != data:
        raise ValueError('Derived summary differs from the released CSV')
    print('Verified 26 GPU files, 320 selections and 16 confirmation rows')
