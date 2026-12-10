from fractions import Fraction
from itertools import product

import numpy as np

from capacity import cut_boundary, independent_supply, mix_closures, radial_boundary, scenario_cut
from pooling import rational_survival, survival
from routing import grid_fabric, paths_from_flow, route_counted


def brute_routes(fabric, ready, closed=frozenset()):
    tile_index = {tile: pos for pos, tile in enumerate(fabric.tiles)}
    targets = {tile: program for program, tile in enumerate(fabric.program_tiles)}
    alternatives = []
    for present, start in zip(ready, fabric.factory_tiles):
        options = []
        if present and start not in closed:
            stack = [(start, 1 << tile_index[start])]
            while stack:
                tile, used = stack.pop()
                if tile in targets:
                    options.append((1 << targets[tile], used))
                column, row = tile
                for neighbor in ((column - 1, row), (column + 1, row), (column, row - 1), (column, row + 1)):
                    if neighbor in tile_index and neighbor not in closed:
                        bit = 1 << tile_index[neighbor]
                        if not used & bit:
                            stack.append((neighbor, used | bit))
        alternatives.append(options)
    outcomes = {0}

    def extend(index, tenants, used):
        if index == len(alternatives):
            outcomes.add(tenants)
            return
        extend(index + 1, tenants, used)
        for chosen, blocked in alternatives[index]:
            if not (tenants & chosen or used & blocked):
                extend(index + 1, tenants | chosen, used | blocked)

    extend(0, 0, 0)
    return sorted(outcomes)


def validation(limit):
    tiles = [(column, row) for column in range(3) for row in range(3)]
    fabric = grid_fabric(tiles, [(0, 0), (0, 1), (0, 2)], [(2, 0), (2, 1), (2, 2)], [0, 0, 1])
    states, masses = independent_supply(3, Fraction(2, 5), Fraction(1, 4))
    masks = np.array([[(mask >> index) & 1 for index in range(3)] for mask in range(8)], dtype=int)
    comparisons, cases, vertices_checked, scan_reductions = 0, 0, 0, 0
    ranks = np.zeros(8, dtype=np.int64)
    blocks = ((), ((1, 1),), ((1, 0), (1, 2)))
    probabilities = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    block_ranks = np.zeros(8, dtype=np.int64)
    for block, probability in zip(blocks, probabilities):
        closed = np.array([tile in block for tile in fabric.tiles])
        for state, mass in zip(states, masses):
            legal = brute_routes(fabric, state, frozenset(block))
            incidence = masks[legal]
            if not block:
                ranks += mass * (incidence @ masks.T).max(axis=0)
            block_ranks += int(6 * probability) * mass * (incidence @ masks.T).max(axis=0)
            cases += 1
            for raw_weights in product(range(limit), repeat=3):
                weights = np.array(raw_weights, dtype=np.int64)
                optimum = (incidence @ weights).max()
                chosen, residual, scans = route_counted(*fabric.arguments(), state, weights, True, closed, None, True)
                regular, flow, unpruned = route_counted(*fabric.arguments(), state, weights, True, closed, None, False)
                assert optimum == int(chosen @ weights) and np.array_equal(chosen, regular)
                assert np.array_equal(residual, flow) and scans <= unpruned
                paths = paths_from_flow(fabric, residual)
                assert sorted(paths) == list(np.flatnonzero(chosen))
                occupied = set()
                for tenant, (factory, path) in paths.items():
                    assert state[factory] and path[0] == fabric.factory_tiles[factory] and path[-1] == fabric.program_tiles[tenant]
                    assert len(set(path)) == len(path) and not occupied.intersection(path) and not set(block).intersection(path)
                    assert all(abs(tail[0] - head[0]) + abs(tail[1] - head[1]) == 1 for tail, head in zip(path, path[1:]))
                    occupied.update(path)
                    vertices_checked += len(path)
                comparisons += 1
                scan_reductions += int(scans < unpruned)
    random = np.random.default_rng(1927)
    demand_checks = 0
    for _ in range(18 if limit < 4 else 150):
        rates = [Fraction(int(item), 31) for item in random.integers(0, 31, size=3)]
        deltas = [sum(rate for rate, bit in zip(rates, mask) if bit) - Fraction(int(rank), int(sum(masses)))
                  for mask, rank in zip(masks, ranks)]
        cut = scenario_cut(fabric, states, masses, rates)
        assert cut['deficit'] == max(deltas)
        mask = sum(1 << index for index in cut['witness'])
        assert deltas[mask] == cut['deficit']
        demand_checks += 1
    direction = [2, 3, 6]
    ratios = radial_boundary(fabric, states, masses, direction)
    assert np.array_equal(ranks, ratios['ranks'])
    assert cut_boundary(fabric, states, masses, direction)['scale'] == ratios['scale']
    joint_states, joint_masses, joint_closed = mix_closures(fabric, states, masses, list(zip(blocks, probabilities)))
    joint = radial_boundary(fabric, joint_states, joint_masses, direction, joint_closed)
    assert np.array_equal(joint['ranks'], block_ranks)
    assert cut_boundary(fabric, joint_states, joint_masses, direction, joint_closed)['scale'] == joint['scale']
    coverage_checks = 0
    for banksize in (1, 2, 3, 4, 6):
        for reserve in range(banksize + 1):
            for crossing in range(banksize + 1):
                assert abs(survival(banksize, reserve, crossing, .5) - float(rational_survival(banksize, reserve, crossing))) < 3e-15
                coverage_checks += 1
    return dict(path_instances=cases, weighted_checks=comparisons, route_vertices_checked=vertices_checked,
                improved_scan_checks=scan_reductions, exact_cut_checks=demand_checks,
                rational_pooling_checks=coverage_checks, radial_scale=str(ratios['scale']),
                blocked_radial_scale=str(joint['scale']))
