"""Check the fixed-group reduction against full-pattern programs on routing grids."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog

from flat_capacity import certified_minimum, compress_banks, flat_rank, routing_flats
from telemetry_study import ROOT, costs_for, instance


def validate(scale):
    directory = ROOT / 'results' / 'assessment' / scale
    full_run = scale == 'full'
    if full_run:
        assert json.loads((directory.parent / 'smoke/flat_validation.json').read_bytes())['complete']
    rows = []
    for layout in (('two0', 'two1', 'two3', 'three') if full_run else ('two1',)):
        fabric, split, _ = instance(layout)
        ranks, patterns = costs_for(fabric, split)
        outputs = len(patterns[0])
        assert outputs == 6
        states = patterns @ (2 ** np.arange(outputs))
        grids = ranks.reshape(len(ranks), -1)[:, np.argsort(states)]
        for trial in range(4 if full_run else 1):
            random = np.random.default_rng(51283 + trial)
            order = random.permutation(outputs).tolist()
            banks = tuple(sum(1 << site for site in order[index:index+2]) for index in range(0, outputs, 2))
            weights = random.multinomial(97, random.dirichlet(np.ones(64)))
            counts = Counter({state: int(mass) for state, mass in enumerate(weights) if mass})
            records = compress_banks(counts, banks)
            matrix = np.asarray([[int((state & bank) == pattern) for state in range(64)]
                                 for bank in banks for pattern in (mask for mask in range(64) if mask & ~bank == 0)])
            rhs = matrix @ weights
            for size in (3, 4):
                groups = combinations(range(len(fabric.terminals)), size)
                for ports in groups if full_run else [next(groups)]:
                    mask = sum(1 << index for index in ports)
                    costs = grids[mask]
                    flats = routing_flats(costs.__getitem__, outputs)
                    assert all(flat_rank(flats, state) == costs[state] for state in range(64))
                    optimum = certified_minimum(flats, records)
                    direct = linprog(costs, A_eq=matrix, b_eq=rhs, bounds=(0, None), method='highs')
                    assert direct.success and abs(float(optimum) - direct.fun) < 1e-7
                    rows.append(dict(layout=layout, trial=trial, ports=list(ports), rank=int(costs[-1]), flats=len(flats),
                                     banks=banks, counts=sorted(counts.items()), mean=str(optimum/Fraction(97))))
    (directory/'flat_validation.json').write_text(json.dumps(dict(complete=True, cases=rows), separators=(',', ':'))+'\n', encoding='utf-8')
    print(len(rows), 'dense objectives; ranks', dict(Counter(record['rank'] for record in rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=['smoke', 'full'])
    validate(parser.parse_args().scale)
