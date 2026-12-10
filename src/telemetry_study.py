"""Population capacity from two bank laws, with integer primal and dual certificates."""

import argparse
import json
from fractions import Fraction
from itertools import product, permutations
from pathlib import Path

import numpy as np
from numba import njit

from bank_transport import transport
from dependence import nested_supply
from placement_runs import three_bank_layout
from routing import bank_fabric, grid_fabric, route


ROOT = Path(__file__).resolve().parents[1]


@njit(cache=True)
def linkage_table(first, following, head, capacity, sources, tiles, terminals, states):
    ranks = np.zeros((1 << len(terminals), len(states)), dtype=np.int64)
    for mask in range(1, len(ranks)):
        members = np.array([(mask >> port) & 1 for port in range(len(terminals))], dtype=np.int64)
        for index, state in enumerate(states):
            selected, _ = route(first, following, head, capacity, sources, tiles, terminals, state, members)
            ranks[mask, index] = selected.sum()
    return ranks


def costs_for(fabric, left_size):
    right_size = len(fabric.source_arcs) - left_size
    patterns = np.array(list(product((0, 1), repeat=left_size + right_size)), dtype=np.int64)
    costs = linkage_table(*fabric.arguments(), patterns)
    return np.ascontiguousarray(costs.reshape(-1, 2**left_size, 2**right_size)), patterns


def instance(name):
    if name == 'three':
        return three_bank_layout(([1, 4], [2, 5])), 3, [2, 2, 5, 5, 4, 4, 4]
    if name == 'split':
        tiles = [(column, row) for column in (0, 1, 3, 4) for row in range(3)]
        return grid_fabric(tiles, [(0, 0), (3, 0), (1, 0), (4, 0)], [(0, 2), (4, 2)], [0, 1]), 2, [1, 1]
    return bank_fabric(3, 4, 2, int(name[-1])), 3, [1, 1, 1, 3, 3, 3]


def bank_counts(size, kind, seed):
    states = np.asarray(list(product((0, 1), repeat=size)), dtype=np.int64)
    hits = states.sum(axis=1)
    if kind == 'independent':
        return np.full(len(states), 64 // len(states), dtype=np.int64)
    if kind == 'rotating':
        chosen = np.flatnonzero((hits == 1) | (hits == size - 1))
        return np.bincount(np.resize(chosen, 64), minlength=len(states)).astype(np.int64)
    if kind == 'common':
        return np.asarray([32] + [0] * (len(states)-2) + [32], dtype=np.int64)
    random = np.random.default_rng(seed)
    probabilities = random.dirichlet(np.full(len(states), 1.5))
    return random.multinomial(64, probabilities).astype(np.int64)


def audit_transport(trials):
    from scipy.optimize import linear_sum_assignment

    for seed in range(trials):
        random = np.random.default_rng(20021 + seed)
        cost = random.integers(0, 8, (4, 5), dtype=np.int64)
        left = random.multinomial(12, [0.25]*4).astype(np.int64)
        right = random.multinomial(12, [0.2]*5).astype(np.int64)
        value, *_ = transport(cost, left, right)
        expanded = np.repeat(np.repeat(cost, left, axis=0), right, axis=1)
        row, column = linear_sum_assignment(expanded)
        assert expanded[row, column].sum() == value
    return trials


def analyze(costs, patterns, left, right, direction):
    total = int(sum(left))
    assert total == int(sum(right))
    count_right = len(right)
    product_weights = np.outer(left, right)
    marginals = [Fraction(int(hit), total**2) for hit in product_weights.ravel() @ patterns]
    nested, masses = nested_supply(marginals)
    pattern_index = {tuple(state): index for index, state in enumerate(patterns)}
    indices = [pattern_index[tuple(state)] for state in nested]
    ranks_nested = costs.reshape(len(costs), -1)[:, indices] @ masses
    bounds = {key: [] for key in ['marginals', 'banks', 'product']}
    least = None
    certificate = {}
    for mask, matrix in enumerate(costs[1:], 1):
        load = sum(weight for port, weight in enumerate(direction) if mask & (1 << port))
        value, allocation, prices_left, prices_right = transport(matrix, left, right)
        bank = Fraction(int(value), total * load)
        marginal = Fraction(int(ranks_nested[mask]), int(sum(masses))*load)
        independent_banks = Fraction(int(np.sum(product_weights * matrix)), total**2 * load)
        assert marginal <= bank <= independent_banks
        for key, rate in zip(bounds, [marginal, bank, independent_banks]):
            bounds[key].append(rate)
        if least is None or bank < least:
            least = bank
            certificate = dict(mask=mask, cost=matrix.tolist(), coupling=allocation.tolist(),
                               left_prices=prices_left.tolist(), right_prices=prices_right.tolist(),
                               unit_cost=int(value), denominator=total*load)
    rates = {key: str(min(values)) for key, values in bounds.items()}
    return dict(rates=rates, left_counts=left.tolist(), right_counts=right.tolist(), denominator=total,
                demand=direction, joint_patterns=len(patterns), crossbank_shape=[len(left), count_right],
                certified_groups=len(costs)-1, limiting=certificate)


def conflicting_minima():
    tiles = [(column, row) for column in (0, 1, 3, 4) for row in range(3)]
    fabric = grid_fabric(tiles, [(0, 0), (3, 0), (1, 0), (4, 0)], [(0, 2), (4, 2)], [0, 1])
    states = np.array([[1,0,1,1],[1,0,0,0],[0,1,1,1],[0,1,0,0]], dtype=np.int64)
    ranks = linkage_table(*fabric.arguments(), states).reshape(4,2,2)
    pairs = list(permutations([0,1]))
    costs = [[int(sum(ranks[mask, index, coupling[index]] for index in range(2))) for coupling in pairs]
             for mask in (1,2)]
    assert costs == [[1,2],[2,1]]
    return dict(source_patterns=states.tolist(), port_costs_by_permutation=costs,
                vertices_of_two_by_two_transport_polytope=pairs)


def run(scale):
    out = ROOT / 'results/assessment' / scale
    out.mkdir(parents=True,exist_ok=True)
    if scale == 'full':
        assert json.loads((out.parent / 'smoke/telemetry.json').read_bytes())['complete']
    checks = audit_transport(12 if scale == 'smoke' else 256)
    rows = []
    for name in (['split'] if scale == 'smoke' else ['split','two0','two1','two2','two3','three']):
        fabric, left_size, base_direction = instance(name)
        costs, patterns = costs_for(fabric, left_size)
        right_size = len(fabric.source_arcs) - left_size
        for kind in ['independent','rotating','common','sampled']:
            for seed in (range(12) if kind == 'sampled' and scale == 'full' else [0]):
                left = bank_counts(left_size, kind, 51811+2*seed)
                right = bank_counts(right_size, kind, 51812+2*seed)
                for demand, direction in [('asymmetric',base_direction),('uniform',[1]*len(base_direction))]:
                    row = analyze(costs, patterns, left, right, direction)
                    rows.append(dict(layout=name, bank_law=kind, seed=seed, profile=demand, **row))
    result = dict(complete=True, design='Exact rational bank laws, arbitrary cross-bank coupling, independent epochs',
                  independent_transport_checks=checks, conflicting_minima=conflicting_minima(), rows=rows)
    (out/'telemetry.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    print('two-bank certificates',len(rows),sum(row['certified_groups'] for row in rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke','full'])
    run(parser.parse_args().scale)
