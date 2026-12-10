import argparse
from fractions import Fraction
from functools import reduce
from itertools import product
import json
from math import gcd, lcm
from pathlib import Path
from time import perf_counter

import numpy as np

from capacity import cut_boundary, radial_boundary, rank_sums
from routing import bank_fabric, grid_fabric


ROOT = Path(__file__).resolve().parents[1]


def integer_masses(probabilities):
    normalizer = lcm(*(probability.denominator for probability in probabilities))
    masses = [int(probability * normalizer) for probability in probabilities]
    common = reduce(gcd, masses)
    return np.array([mass // common for mass in masses], dtype=np.int64)


def nested_supply(marginals):
    levels = sorted(set(marginals) | {Fraction(0), Fraction(1)})
    states = [[int(probability >= endpoint) for probability in marginals] for endpoint in levels[1:]]
    masses = integer_masses([high - low for low, high in zip(levels, levels[1:])])
    return np.array(states, dtype=np.int64), masses


def product_supply(marginals):
    states = np.array(list(product((0, 1), repeat=len(marginals))), dtype=np.int64)
    probabilities = []
    for row in states:
        mass = Fraction(1)
        for ready, yield_probability in zip(row, marginals):
            mass *= yield_probability if ready else 1 - yield_probability
        probabilities.append(mass)
    masses = integer_masses(probabilities)
    return states[masses > 0], masses[masses > 0]


def verify_dependence(repetitions):
    tiles = [(column, row) for column in range(3) for row in range(3)]
    fabric = grid_fabric(tiles, [(0, 0), (0, 1), (0, 2)], [(2, 0), (2, 1), (2, 2)], [0, 1, 1])
    states = np.array(list(product((0, 1), repeat=3)), dtype=np.int64)
    random = np.random.default_rng(97331)
    for _ in range(repetitions):
        masses = random.integers(0, 5, size=len(states), dtype=np.int64)
        masses[0] += 1
        total = int(masses.sum())
        marginals = [Fraction(int(mass), total) for mass in masses @ states]
        nested, nested_masses = nested_supply(marginals)
        assert all(Fraction(int(mass), int(nested_masses.sum())) == marginal
                   for mass, marginal in zip(nested_masses @ nested, marginals))
        actual = rank_sums(*fabric.arguments(), states, masses)
        worst = rank_sums(*fabric.arguments(), nested, nested_masses)
        assert all(Fraction(int(low), int(nested_masses.sum())) <= Fraction(int(high), total)
                   for low, high in zip(worst, actual))
        direction = random.integers(1, 5, size=3).tolist()
        assert cut_boundary(fabric, nested, nested_masses, direction)['scale'] == radial_boundary(
            fabric, nested, nested_masses, direction)['scale']
    return repetitions * 7


def study(full):
    checks = verify_dependence(150 if full else 12)
    direction = [1] * 4 + [3] * 4
    widths = (0, 1, 2, 3, 4) if full else (1, 2)
    laws = {'equal': [Fraction(1, 2)] * 8,
            'rare_right': [Fraction(1, 2)] * 6 + [Fraction(1, 20)] * 2,
            'distinct': [Fraction(3, 4), Fraction(1, 2), Fraction(1, 4), Fraction(1, 2),
                         Fraction(1, 4), Fraction(3, 4), Fraction(1, 20), Fraction(3, 5)]}
    records = []
    for width in widths:
        fabric = bank_fabric(bridges=width)
        for name, marginals in laws.items():
            independent, independent_masses = product_supply(marginals)
            nested, nested_masses = nested_supply(marginals)
            exact = radial_boundary(fabric, independent, independent_masses, direction)
            worst = radial_boundary(fabric, nested, nested_masses, direction)
            witness = cut_boundary(fabric, nested, nested_masses, direction)
            assert worst['scale'] == witness['scale'] <= exact['scale']
            records.append(dict(width=width, law=name, marginals=[str(item) for item in marginals],
                                independent=str(exact['scale']), guaranteed=str(worst['scale']),
                                independent_throughput=float(sum(direction) * exact['scale']),
                                guaranteed_throughput=float(sum(direction) * worst['scale']),
                                binding_sets=worst['masks'], states=len(nested)))

    scales = []
    for bank in ((4, 8, 16, 32) if full else (4,)):
        number = 2 * bank
        fabric = bank_fabric(bank, bank + 2, bank - 2, 2)
        marginals = [Fraction(index + 1, number + 1) for index in range(number)]
        states, masses = nested_supply(marginals)
        start = perf_counter()
        proof = cut_boundary(fabric, states, masses, [1] * bank + [3] * bank)
        scales.append(dict(factories=number, routing_states=len(states), arcs=proof['arcs'],
                           guaranteed=str(proof['scale']), cuts=len(proof['iterations']), seconds=perf_counter() - start))
    return dict(coalition_checks=checks, sensitivity=records, scalability=scales)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=('smoke', 'full'))
    options = parser.parse_args()
    target = ROOT / 'results' / options.scale / 'dependence.json'
    if options.scale == 'full' and not (ROOT / 'results' / 'smoke' / 'dependence.json').exists():
        parser.error('Run the small dependence study first.')
    target.parent.mkdir(exist_ok=True, parents=True)
    outcome = study(options.scale == 'full')
    target.write_text(json.dumps(outcome, indent=2) + '\n', encoding='utf-8')
    print('Checked', outcome['coalition_checks'], 'coalition bounds against correlated distributions.')
    for row in outcome['scalability']:
        print(row['factories'], 'factories,', row['routing_states'], 'states, guaranteed rate', row['guaranteed'])
