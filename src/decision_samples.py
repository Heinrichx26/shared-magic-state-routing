"""Select five of six sites on training data and certify the choice on fresh records."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from math import log, sqrt

import numpy as np

from bank_transport import transport
from telemetry_study import ROOT, costs_for, instance


def alternatives():
    fabric, bank_size, demand = instance('two1')
    costs, patterns = costs_for(fabric, bank_size)
    indices = {tuple(pattern): index for index, pattern in enumerate(patterns)}
    designs = []
    for sites in combinations(range(6), 5):
        retained = np.array([int(site in sites) for site in range(6)])
        indices_kept = [indices[tuple(pattern*retained)] for pattern in patterns]
        clipped = costs.reshape((len(costs), -1))[:, indices_kept].reshape(costs.shape)
        designs.append((sites, np.ascontiguousarray(clipped[1:])))
    loads = [sum(weight for index, weight in enumerate(demand) if mask >> index & 1)
             for mask in range(1, len(costs))]
    return designs, loads


def fitted(designs, loads, left, right):
    output = []
    for sites, matrices in designs:
        duals, scores = [], []
        for cost, load in zip(matrices, loads):
            value, _, row_price, col_price = transport(cost, left, right)
            scores.append(Fraction(int(value), int(left.sum())*load))
            duals.append((row_price, col_price))
        output.append((min(scores), sites, duals))
    return max(output, key=lambda row: row[0])


def run(scale):
    out = ROOT/'results/assessment'/scale
    if scale == 'full':
        assert json.loads((out.parent/'smoke/decision_samples.json').read_bytes())['complete']
    frontier = json.loads((out/'bank_validation.json').read_bytes())['enabled_factory_frontier'][5]
    true_rates = {tuple(row['sites']): Fraction(row['rates']['banks']) for row in frontier['choices']}
    designs, loads = alternatives()
    records = []
    for count in ([512, 2048, 8192, 32768] if scale=='full' else [256]):
        for seed in range(32 if scale=='full' else 2):
            generator = np.random.default_rng(456701+seed)
            train_left, train_right, hold_left, hold_right = generator.multinomial(count, [1/8]*8, 4)
            point, sites, duals = fitted(designs, loads, train_left, train_right)
            def validation_lower(multiplicity):
                penalty = sqrt(log(2*multiplicity/.05)/(2*count))
                return min(max(0., (row@hold_left+col@hold_right)/count - (np.ptp(row)+np.ptp(col))*penalty)/load
                           for (row,col), load in zip(duals, loads))

            lower = validation_lower(len(loads))
            radial = validation_lower(1)
            assert radial >= lower
            truth = true_rates[sites]
            records.append(dict(samples_per_bank_per_split=count, seed=456701+seed, sites=sites,
                                fitted=str(point), exact=str(truth), lower95=float(lower),
                                chosen_best=truth==max(true_rates.values()), covers=bool(lower<=float(truth)+1e-12),
                                certified_target=bool(lower>=.2), radial_lower95=float(radial),
                                radial_covers=bool(radial<=float(truth)+1e-12), radial_target=bool(radial>=.2)))
    result = dict(complete=True, target='1/5', candidate_sites=6, budget=5, rows=records)
    (out/'decision_samples.json').write_text(json.dumps(result,indent=1)+'\n', encoding='utf-8')
    print(scale, [(count, sum(row['certified_target'] for row in records if row['samples_per_bank_per_split']==count))
                  for count in sorted({row['samples_per_bank_per_split'] for row in records})])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    run(parser.parse_args().scale)
