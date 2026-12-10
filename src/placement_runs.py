from fractions import Fraction
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np

from capacity import cut_boundary, independent_supply, mix_closures, radial_boundary
from checks import brute_routes
from placement import (add_factory, exact_portfolio, exact_single_placement, expand_portfolio,
                       extend_supply, rank_and_gains, with_factories)
from routing import bank_fabric, grid_fabric


def check_marginals():
    tiles = [(column, row) for row in range(3) for column in range(3)]
    trials = 0
    for blocked in ((), ((1, 1),), ((1, 0), (1, 1))):
        fabric = grid_fabric([tile for tile in tiles if tile not in blocked],
                             [(0, 0), (0, 2)], [(2, 0), (2, 1), (2, 2)], [0, 1, 1])
        candidates = [tile for tile in fabric.tiles if tile not in fabric.factory_tiles + fabric.program_tiles]
        states, masses = independent_supply(2, Fraction(2, 5), Fraction(1, 4))
        vertices = fabric.graph.head[fabric.tile_arcs[[fabric.tiles.index(tile) for tile in candidates]] ^ 1]
        extensions = [add_factory(fabric, tile) for tile in candidates]
        for mask in range(1, 1 << len(fabric.terminals)):
            members = np.array([(mask >> program) & 1 for program in range(len(fabric.terminals))], dtype=np.int64)
            for ready in states:
                normal_rank = max((entry & mask).bit_count() for entry in brute_routes(fabric, ready))
                base, gains = rank_and_gains(*fabric.arguments(), ready[None, :], np.ones(1, dtype=np.int64), members, vertices)
                assert normal_rank == base
                for gain, extension in zip(gains, extensions):
                    extended_rank = max((entry & mask).bit_count() for entry in brute_routes(extension, [*ready, 1]))
                    assert extended_rank == base + gain
                    trials += 1
        for direction in ([1, 1, 1], [1, 2, 3], [4, 1, 1]):
            p = Fraction(2, 3)
            boosted, boosted_masses = extend_supply(states, masses, p)
            exact = exact_single_placement(fabric, candidates, states, masses, direction, p)
            best = max(radial_boundary(extension, boosted, boosted_masses, direction)['scale'] for extension in extensions)
            assert best == exact['scale']
    return trials


def three_bank_layout(crossings, additional_blocks=()):
    width, height = 11, 7
    boundary = {3: crossings[0], 7: crossings[1]}
    tiles = [(column, row) for column in range(width) for row in range(height)
             if (column not in boundary or row in boundary[column]) and (column, row) not in additional_blocks]
    factories = [(0, 0), (0, 2), (0, 4), (5, 0), (10, 0), (10, 2)]
    programs = [(0, 6), (2, 6), (4, 6), (6, 6), (8, 6), (10, 5), (10, 6)]
    bridges = [(column, row) for column, rows in boundary.items() for row in rows]
    return grid_fabric(tiles, factories, programs, [0, 0, 1, 1, 2, 2, 2], bridges)


def placement_grid(full):
    checks = check_marginals()
    cases = [
        ('two_banks', bank_fabric(4, 5, 2, 1), [1] * 4 + [3] * 4),
        ('middle_demand', three_bank_layout(([1, 4], [3])), [1, 1, 4, 4, 2, 2, 2]),
        ('right_demand', three_bank_layout(([2], [1, 4])), [1, 2, 1, 2, 4, 4, 4]),
        ('irregular', three_bank_layout(([1, 4], [1, 4]), [(5, 3), (5, 4), (8, 5), (9, 1)]), [3, 1, 1, 4, 4, 1, 3]),
        ('even_demand', three_bank_layout(([1, 4], [2, 5])), [1] * 7),
        ('intermittent', three_bank_layout(([1, 4], [2, 5])), [1, 1, 3, 3, 4, 4, 4]),
    ]
    records = []
    for case, fabric, direction in (cases if full else [*cases[:2], cases[-1]]):
        forbidden = set(fabric.factory_tiles + fabric.program_tiles + fabric.bridge_tiles)
        candidates = [tile for tile in fabric.tiles if tile not in forbidden]
        if not full:
            candidates = candidates[::7]
        readiness, masses = independent_supply(len(fabric.factory_tiles))
        shut, expanded_shut, occupied = None, None, ()
        if case == 'intermittent':
            occupied = ((7, 2), (7, 5))
            readiness, masses, shut = mix_closures(fabric, readiness, masses,
                                                   [((), Fraction(3, 4)), (occupied, Fraction(1, 4))])
            expanded_shut = np.repeat(shut, 2, axis=0)
        baseline = cut_boundary(fabric, readiness, masses, direction, shut)['scale']
        probability = Fraction(1, 2)
        start = perf_counter()
        result = exact_single_placement(fabric, candidates, readiness, masses, direction, probability, shut)
        search_sec = perf_counter() - start
        extended, extended_masses = extend_supply(readiness, masses, probability)
        start = perf_counter()
        reference = [cut_boundary(add_factory(fabric, tile), extended, extended_masses, direction, expanded_shut)
                     for tile in candidates]
        enumeration_sec = perf_counter() - start
        optimum = max(record['scale'] for record in reference)
        assert result['scale'] == optimum
        assert all(Fraction(bound) >= record['scale'] for bound, record in zip(result['site_upper_bounds'], reference))
        exact_sites = [tile for tile, record in zip(candidates, reference) if record['scale'] == optimum]
        assert result['tile'] in exact_sites
        records.append(dict(case=case, sites=len(candidates), optimum=str(optimum), no_addition=str(baseline),
                            optimum_gain=float(optimum - baseline), direction=direction, best_site=result['tile'],
                            cut_queries=len(result['attempts']), evaluated_coalitions=len(result['refinements']),
                            reference_queries=sum(len(record['iterations']) for record in reference),
                            search_seconds=search_sec, enumeration_seconds=enumeration_sec, best_sites=exact_sites,
                            factory_tiles=fabric.factory_tiles, program_tiles=fabric.program_tiles, routing_tiles=fabric.tiles,
                            bridge_tiles=fabric.bridge_tiles, intermittently_closed=occupied,
                            sites_exact=[str(record['scale']) for record in reference],
                            candidates=candidates, refinements=result['refinements'], attempts=result['attempts'],
                            marginal_comparisons=checks))
    return records


def portfolio_grid(full):
    layout = three_bank_layout(([1, 4], [2, 5]))
    separated = grid_fabric([(column, row) for column in (0, 2, 4) for row in range(4)],
                            [(0, 0), (2, 0), (4, 0)], [(0, 3), (2, 3), (4, 3)], [0, 1, 2])
    cases = [
        ('banks', bank_fabric(4, 5, 2, 1), [1] * 4 + [3] * 4, 2,
         [(0, 5), (2, 3), (3, 5), (10, 3), (10, 5), (7, 3), (8, 5), (9, 4), (8, 1), (10, 4)]),
        ('three_banks', layout, [2, 2, 5, 5, 4, 4, 4], 3,
         [(0, 3), (1, 1), (2, 3), (4, 4), (5, 3), (6, 2), (8, 0), (10, 1), (9, 4), (9, 5)]),
        ('separated', separated, [1] * 3, 3, [(column, row) for column in (0, 2, 4) for row in (1, 2)]),
    ]
    rows = []
    for case, fabric, direction, maximum_budget, candidates in (cases if full else [cases[0], cases[-1]]):
        if not full and case == 'banks':
            candidates = candidates[::2]
        assert not set(candidates).intersection(fabric.factory_tiles + fabric.program_tiles + fabric.bridge_tiles)
        states, masses = independent_supply(len(fabric.factory_tiles))
        p = Fraction(1, 2)
        for budget in ((2, 3) if case == 'three_banks' else (maximum_budget,)):
            expanded, weights, _ = expand_portfolio(states, masses, p, budget)
            start = perf_counter()
            proof = exact_portfolio(fabric, candidates, budget, states, masses, direction, p)
            elapsed = perf_counter() - start
            start = perf_counter()
            reference = {portfolio: cut_boundary(with_factories(fabric, candidates, portfolio), expanded, weights, direction)
                         for portfolio in combinations(range(len(candidates)), budget)}
            enum_seconds = perf_counter() - start
            best = max(record['scale'] for record in reference.values())
            assert proof['complete'] and best == proof['scale'] and reference[proof['portfolio']]['scale'] == best
            limited = exact_portfolio(fabric, candidates, budget, states, masses, direction, p, max_evaluated=1)
            assert limited['scale'] <= best <= limited['upper']
            greedy = []
            partial_fabric = fabric
            for _ in range(budget):
                available = [index for index in range(len(candidates)) if index not in greedy]
                greedy_step = exact_single_placement(partial_fabric, [candidates[index] for index in available], states, masses, direction, p)
                index = candidates.index(greedy_step['tile'])
                greedy.append(index)
                partial_fabric = add_factory(partial_fabric, greedy_step['tile'])
                states, masses = extend_supply(states, masses, p)
            greedy_exact = reference[tuple(sorted(greedy))]['scale']
            states, masses = independent_supply(len(fabric.factory_tiles))
            rows.append(dict(case=case, budget=budget, portfolios=len(reference), evaluated=len(proof['evaluated']),
                             exact=str(best), greedy=str(greedy_exact), best_portfolio=[candidates[index] for index in proof['portfolio']],
                             greedy_portfolio=[candidates[index] for index in greedy], cut_queries=sum(row['queries'] for row in proof['attempts']),
                             reference_queries=sum(len(record['iterations']) for record in reference.values()),
                             seconds=elapsed, exhaustive_seconds=enum_seconds, coalitions=proof['coalitions'],
                             generated_nodes=proof['generated_nodes'],
                             one_evaluation_interval=[str(limited['scale']), str(limited['upper'])],
                             candidates=candidates, direction=direction, attempts=proof['attempts'],
                             reference=[dict(portfolio=portfolio, exact=str(record['scale'])) for portfolio, record in reference.items()]))
    return rows


def placement_stress():
    fabric = three_bank_layout(([1, 4], [2, 5]))
    direction = [2, 2, 5, 5, 4, 4, 4]
    forbidden = set(fabric.factory_tiles + fabric.program_tiles + fabric.bridge_tiles)
    candidates = [tile for tile in fabric.tiles if tile not in forbidden]
    states, masses = independent_supply(len(fabric.factory_tiles))
    budget = 3
    start = perf_counter()
    proof = exact_portfolio(fabric, candidates, budget, states, masses, direction, max_evaluated=96)
    elapsed = perf_counter() - start
    return dict(candidates=candidates, budget=budget, portfolios=comb(len(candidates), budget),
                solved=len(proof['evaluated']), generated_nodes=proof['generated_nodes'],
                lower=str(proof['scale']), upper=str(proof['upper']), complete=proof['complete'],
                best_sites=[candidates[index] for index in proof['portfolio']],
                cut_queries=sum(row['queries'] for row in proof['attempts']), seconds=elapsed, coalitions=proof['coalitions'])
