"""Validate universal coupling candidates against unrestricted group transportation."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from time import perf_counter

import numpy as np

from asymmetric_pairs import asymmetric_capacity, candidate_couplings, normalized_counts
from bank_transport import transport
from routing import bank_fabric
from telemetry_study import ROOT, costs_for


def on_simplex(total):
    return [np.bincount(entries, minlength=4).tolist()
            for entries in combinations_with_replacement(range(4), total)]


def audit(one_layout, laws):
    histogram = Counter()
    examples = []
    costs, _ = costs_for(one_layout, 2)
    for left, right in laws:
        candidates = np.stack(list(candidate_couplings(left, right)))
        all_vertices = sum(1 for _ in candidate_couplings(left, right, prune=False))
        histogram[(len(candidates), all_vertices)] += 1
        rows, columns = (np.asarray(values, dtype=np.int64) for values in normalized_counts(left, right))
        assert np.all(candidates.sum(axis=2) == rows) and np.all(candidates.sum(axis=1) == columns)
        predicted = (costs.reshape((-1, 16)) @ candidates.reshape((-1, 16)).T).min(axis=1)
        for mask, matrix in enumerate(costs[1:], 1):
            exact, *_ = transport(matrix, rows, columns)
            assert int(predicted[mask]) == exact
        if not examples or len(candidates) > examples[-1]['candidates']:
            examples.append(dict(left=left, right=right, candidates=len(candidates),
                                 profile=list(map(int, predicted[1:]))))
    return dict(histogram=[[size, unpruned, cases] for (size, unpruned), cases in sorted(histogram.items())],
                laws=sum(histogram.values()), groups=len(costs)-1, increasing_size_examples=examples)


def run(scale):
    full = scale == 'full'
    path = ROOT/'results/assessment'/scale
    if full:
        assert json.loads((path.parent/'smoke/asymmetric_pairs.json').read_bytes())['complete']
    path.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(69071)
    dense = [(generator.multinomial(29, generator.dirichlet([1.5]*4)).tolist(),
              generator.multinomial(31, generator.dirichlet([1.5]*4)).tolist())
             for _ in range(240 if full else 4)]
    lattice = bank_fabric(3, 2, 2, 1)
    combinations = list(product(on_simplex(4 if full else 2), repeat=2))
    audits = [audit(lattice, combinations), audit(bank_fabric(3, 2, 2, 0), dense)]
    stress = []
    left, right = [3, 7, 5, 1], [1, 2, 6, 7]
    for ports in ([8, 16, 32, 64, 128] if full else [8]):
        fabric = bank_fabric(ports//2, 2, 2, 1)
        demand = [1]*(ports//2) + [3]*(ports//2)
        start = perf_counter()
        rate, witnesses = asymmetric_capacity(fabric, left, right, demand)
        elapsed = perf_counter()-start
        if ports == 8:
            costs, _ = costs_for(fabric, 2)
            full_rows = np.array(left, dtype=np.int64)
            full_cols = np.array(right, dtype=np.int64)
            truth = min(Fraction(int(transport(costs[mask], full_rows, full_cols)[0]),
                                 sum(left)*sum(value for index, value in enumerate(demand) if mask >> index & 1))
                        for mask in range(1, len(costs)))
            assert rate == truth
        stress.append(dict(ports=ports, left=left, right=right, demand=demand, rate=str(rate),
                           seconds=elapsed, certificates=witnesses))
    result = dict(complete=True, simplex_denominator=4 if full else 2, unequal_sample_sizes=[29, 31],
                  dense_seed=69071, audits=audits, stress=stress)
    (path/'asymmetric_pairs.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    print(scale, 'laws', sum(row['laws'] for row in audits), 'group checks',
          sum(row['laws']*row['groups'] for row in audits), 'largest', stress[-1]['ports'], stress[-1]['rate'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    run(parser.parse_args().scale)
