from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
from numba import njit

from capacity import independent_supply
from placement_runs import three_bank_layout
from routing import GraphBuilder, minimum_cut
from summarize import ROOT, read_results


def flow_graph(fabric, extra_tiles):
    adjacency = GraphBuilder(fabric.graph.size + 1)
    adjacency.links.extend(fabric.graph.links)
    tile_index = {tile: index for index, tile in enumerate(fabric.tiles)}
    additions = [adjacency.add(0, int(fabric.graph.head[fabric.tile_arcs[tile_index[tile]] ^ 1])) for tile in extra_tiles]
    endpoints = [adjacency.add(int(terminal), fabric.graph.size) for terminal in fabric.terminals]
    return adjacency.build(), np.asarray(additions, dtype=np.int32), np.asarray(endpoints, dtype=np.int32)


@njit(cache=True, nogil=True)
def all_single_gains(first, following, head, capacity, sink, existing, added, endpoints, states, membership):
    ranks = np.empty(len(states), dtype=np.int64)
    gains = np.empty((len(states), len(added)), dtype=np.uint8)
    original = capacity.copy()
    original[endpoints] = membership
    original[added] = 0
    for index, ready in enumerate(states):
        original[existing] = ready
        baseline, _ = minimum_cut(first, following, head, original, sink)
        ranks[index] = baseline
        for site, arc in enumerate(added):
            original[arc] = 1
            augmented, _ = minimum_cut(first, following, head, original, sink)
            assert 0 <= augmented - baseline <= 1
            gains[index, site] = augmented - baseline
            original[arc] = 0
    return ranks, gains


@njit(cache=True, nogil=True)
def all_coalition_ranks(first, following, head, capacity, sink, sources, endpoints, states, masses):
    sums = np.zeros(1 << len(endpoints), dtype=np.int64)
    original = capacity.copy()
    for mask in range(1, len(sums)):
        for index, arc in enumerate(endpoints):
            original[arc] = (mask >> index) & 1
        for state, mass in zip(states, masses):
            original[sources] = state
            value, _ = minimum_cut(first, following, head, original, sink)
            sums[mask] += value * mass
    return sums


def verify(scaled, exhaustive):
    fabric = three_bank_layout(([1, 4], [2, 5]))
    chosen = next(row for row in exhaustive if row['case'] == 'three_banks' and row['budget'] == scaled['budget'])
    tiles = list(map(tuple, scaled['candidates']))
    selected = list(map(tuple, chosen['best_portfolio']))
    assert len(selected) == scaled['budget'] and set(selected) <= set(tiles)
    direction = chosen['direction']
    budget = scaled['budget']
    states, masses = independent_supply(len(fabric.factory_tiles))
    graph, added, endpoints = flow_graph(fabric, tiles)
    normalizer = int(masses.sum())
    denominator = 1 << budget
    truncated = [[sum(min(room, hit) * comb(size, hit) for hit in range(size + 1)) << (budget - size)
                  for size in range(budget + 1)] for room in range(budget + 1)]
    constraints = []
    for coalition in scaled['coalitions']:
        membership = np.array([int(index in coalition) for index in range(len(direction))], dtype=np.int64)
        ranks, gains = all_single_gains(graph.first, graph.following, graph.head, graph.capacity, fabric.graph.size,
                                         fabric.source_arcs, added, endpoints, states, membership)
        groups = Counter()
        for rank, success, mass in zip(ranks, gains, masses):
            room = min(budget, len(coalition) - rank)
            if room and success.any():
                mask = int.from_bytes(np.packbits(success, bitorder='little').tobytes(), 'little')
                groups[(int(room), mask)] += int(mass)
        base = int(masses @ ranks) * denominator
        divisor = denominator * normalizer * sum(direction[index] for index in coalition)
        constraints.append((base, divisor, groups))

    upper = Fraction(0)
    portfolios = 0
    for sites in combinations(range(len(tiles)), budget):
        mask = sum(1 << site for site in sites)
        upper = max(upper, min(Fraction(base + sum(mass * truncated[room][(mask & available).bit_count()]
                                                  for (room, available), mass in groups.items()), divisor)
                               for base, divisor, groups in constraints))
        portfolios += 1
    assert portfolios == scaled['portfolios'] and upper == Fraction(scaled['upper'])

    graph, added, endpoints = flow_graph(fabric, selected)
    states, masses = independent_supply(len(fabric.factory_tiles) + budget)
    sources = np.concatenate([fabric.source_arcs, added])
    ranks = all_coalition_ranks(graph.first, graph.following, graph.head, graph.capacity, fabric.graph.size,
                               sources, endpoints, states, masses)
    lower = min(Fraction(int(ranks[mask]), int(masses.sum()) * sum(direction[index] for index in range(len(direction))
                                                                if mask & (1 << index))) for mask in range(1, len(ranks)))
    assert lower == Fraction(chosen['exact']) == upper
    return dict(candidate_sites=len(tiles), factories_added=budget, portfolios=portfolios,
                coalitions_for_upper=scaled['coalitions'], lower=str(lower), upper=str(upper), sites=selected,
                per_state_site_checks=len(tiles) * normalizer * len(constraints), lower_coalitions=len(ranks)-1)


if __name__ == '__main__':
    directory = ROOT / 'results' / 'full'
    data = read_results(directory)
    proof = verify(data['placement_stress'], data['portfolios'])
    (directory / 'placement_certificate.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    print(f"Verified the global optimum {proof['lower']} over {proof['portfolios']:,} portfolios.")
