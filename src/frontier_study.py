"""Compare bank guarantees with block-moment, rate-matching and enumeration baselines."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from time import perf_counter

import numpy as np

from enumeration_baseline import enumerate_groups
from moment_baseline import moment_guarantee
from pair_extremes import pair_capacity
from rate_baseline import rate_matching
from routing import bank_fabric
from telemetry_study import ROOT, analyze, costs_for, instance


def configuration_rows(scale):
    source = json.loads((ROOT/'results/assessment'/scale/'telemetry.json').read_bytes())
    cache, rows = {}, []
    for row in source['rows']:
        name = row['layout']
        if name not in cache:
            fabric, split, _ = instance(name)
            cache[name] = costs_for(fabric, split)
        costs, patterns = cache[name]
        moment, mask = moment_guarantee(costs, patterns, row['left_counts'], row['right_counts'], row['demand'])
        rates = {key: float(Fraction(value)) for key, value in row['rates'].items()}
        assert rates['marginals'] - 1e-9 <= moment <= rates['banks'] + 1e-9
        rows.append(dict(layout=name, law=row['bank_law'], seed=row['seed'], profile=row['profile'],
                         bank_sizes=[len(row['left_counts']).bit_length()-1, len(row['right_counts']).bit_length()-1],
                         marginal=rates['marginals'], moment=moment, bank=rates['banks'], product=rates['product'],
                         rate_matching=rate_matching(row['left_counts'], row['right_counts'], row['demand'])))
    return rows


def design_rows():
    fabric, split, demand = instance('two1')
    costs, patterns = costs_for(fabric, split)
    raw = costs.reshape(len(costs), -1)
    index = {tuple(bits): number for number, bits in enumerate(patterns)}
    law = np.full(8, 8, dtype=np.int64)
    rows = []
    for size in (5, 6):
        for sites in combinations(range(6), size):
            active = np.array([int(site in sites) for site in range(6)])
            retained = [index[tuple(bits*active)] for bits in patterns]
            clipped = np.ascontiguousarray(raw[:, retained]).reshape(costs.shape)
            exact = analyze(clipped, patterns, law, law, demand)['rates']
            moment, _ = moment_guarantee(clipped, patterns, law, law, demand)
            rows.append(dict(sites=[site+1 for site in sites], marginal=float(Fraction(exact['marginals'])),
                             moment=moment, bank=float(Fraction(exact['banks'])), bank_exact=exact['banks'],
                             product=float(Fraction(exact['product'])),
                             rate_matching=rate_matching(law, law, demand, active)))
    return rows


def scaling_rows(scale):
    rows = []
    left = right = [2, 1, 1, 2]
    exhaustive = [4, 6, 8] if scale == 'smoke' else [4, 6, 8, 10, 12, 14, 16]
    largest = [8] if scale == 'smoke' else [16, 32, 64, 128, 256]
    for ports in sorted(set(exhaustive + largest)):
        fabric = bank_fabric(ports//2, 2, 2, 1)
        demand = [1]*(ports//2) + [3]*(ports//2)
        start = perf_counter()
        rate, certificates = pair_capacity(fabric, left, right, demand)
        record = dict(ports=ports, rate=str(rate), cut_seconds=perf_counter()-start,
                      cuts=sum(len(item['cuts']) for item in certificates))
        if ports in exhaustive:
            enumerated, timing = enumerate_groups(fabric, left, right, demand, generic_groups=min(2**ports-1, 256))
            assert enumerated == rate
            record.update(timing)
        rows.append(record)
        print('ports', ports, record, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    scale = parser.parse_args().scale
    out = ROOT/'results/assessment'/scale
    if scale == 'full':
        assert json.loads((out.parent/'smoke/frontier.json').read_bytes())['complete']
    result = dict(complete=True, configurations=configuration_rows(scale), design=design_rows(),
                  scaling=scaling_rows(scale))
    (out/'frontier.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
