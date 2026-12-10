"""Check placement certificates with direct flows on all candidate triples."""

import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb
from time import perf_counter

import numpy as np
from numba import njit

from capacity import boundary_from_ranks, rank_sums
from dependence import nested_supply
from placement_runs import three_bank_layout
from robust_placement import exact_robust_portfolio
from routing import minimum_cut
from summarize import ROOT
from verify_placement import all_coalition_ranks, flow_graph


DIRECTION = [2, 2, 5, 5, 4, 4, 4]
ORIGINAL_YIELDS = [Fraction(3, 4), Fraction(1, 2), Fraction(1, 3),
                   Fraction(2, 3), Fraction(1, 2), Fraction(1, 4)]
SHORTLIST = [(0, 3), (8, 0), (9, 4), (1, 1), (2, 3),
             (4, 4), (5, 3), (6, 2), (10, 1), (9, 5)]


@njit(cache=True)
def group_ranks(first, following, head, capacity, sink, factory_arcs, candidate_arcs,
                endpoints, members, states, masses, portfolios):
    """Exact expected group-rank numerators for every physical portfolio."""
    caps = capacity.copy()
    caps[endpoints] = members
    caps[candidate_arcs] = 0
    totals = np.zeros(len(portfolios), dtype=np.int64)
    for scenario, (ready, mass) in enumerate(zip(states, masses)):
        caps[factory_arcs] = ready[:-1]
        if ready[-1] == 0:
            rank, _ = minimum_cut(first, following, head, caps, sink)
            totals += mass * rank
        else:
            for index, portfolio in enumerate(portfolios):
                arcs = candidate_arcs[portfolio]
                caps[arcs] = 1
                rank, _ = minimum_cut(first, following, head, caps, sink)
                totals[index] += mass * rank
                caps[arcs] = 0
    return totals


def correlated_checks(fabric, trials):
    states = np.asarray(list(product((0, 1), repeat=len(fabric.source_arcs))), dtype=np.int64)
    for trial in range(trials):
        weights = np.random.default_rng(38017 + trial).integers(0, 6, len(states))
        weights[0] += 1
        total = int(weights.sum())
        q = [Fraction(int(value), total) for value in weights @ states]
        nested, masses = nested_supply(q)
        normalizer = int(masses.sum())
        assert all(Fraction(int(value), normalizer) == target for value, target in zip(masses @ nested, q))
        observed = rank_sums(*fabric.arguments(), states, weights)
        lower = rank_sums(*fabric.arguments(), nested, masses)
        assert np.all(lower * total <= observed * normalizer)
    return trials * ((1 << len(fabric.terminals)) - 1)


def run(scale):
    full = scale == 'full'
    fabric = three_bank_layout(([1, 4], [2, 5]))
    reserved = set(fabric.factory_tiles + fabric.program_tiles + fabric.bridge_tiles)
    allowed = [tile for tile in fabric.tiles if tile not in reserved]
    candidates = allowed if full else SHORTLIST
    assert set(candidates) <= set(allowed)
    budget = 3 if full else 2
    start = perf_counter()
    search, states, masses = exact_robust_portfolio(fabric, candidates, budget, ORIGINAL_YIELDS, DIRECTION)
    search_seconds = perf_counter() - start
    assert search['complete']
    chosen = [candidates[i] for i in search['portfolio']]
    total = int(masses.sum())
    n = len(DIRECTION)
    portfolios = np.asarray(list(combinations(range(len(candidates)), budget)), dtype=np.int32)
    assert len(portfolios) == comb(len(candidates), budget)
    graph, added, endpoints = flow_graph(fabric, candidates)

    # All 127 groups verify the feasible layout. Only the search witnesses are
    # needed to bound every triple in the large case. The small case uses all groups.
    witnesses = search['coalitions'] if full else [
        tuple(i for i in range(n) if mask & (1 << i)) for mask in range(1, 1 << n)
    ]
    upper = [Fraction(1, max(DIRECTION))] * len(portfolios)
    for group in witnesses:
        members = np.array([int(i in group) for i in range(n)], dtype=np.int64)
        sums = group_ranks(graph.first, graph.following, graph.head, graph.capacity, fabric.graph.size,
                           fabric.source_arcs, added, endpoints, members, states, masses, portfolios)
        denominator = total * sum(DIRECTION[i] for i in group)
        upper = [min(previous, Fraction(int(value), denominator)) for previous, value in zip(upper, sums)]
    group_upper = max(upper)

    feasible_graph, sites, endpoints = flow_graph(fabric, chosen)
    selected_states = np.column_stack((states[:, :-1], np.repeat(states[:, -1:], budget, axis=1)))
    sources = np.concatenate((fabric.source_arcs, sites))
    ranks = all_coalition_ranks(feasible_graph.first, feasible_graph.following, feasible_graph.head,
                                feasible_graph.capacity, fabric.graph.size, sources, endpoints, selected_states, masses)
    feasible = boundary_from_ranks(ranks, total, DIRECTION)
    assert group_upper == feasible['scale'] == search['scale'] == search['upper']

    start_ranks = rank_sums(*fabric.arguments(), states[:, :-1], masses)
    initial = boundary_from_ranks(start_ranks, total, DIRECTION)['scale']
    trials = 20 if full else 5
    checks = correlated_checks(fabric, trials)
    return dict(scale=scale, complete=True, globally_optimal=search['complete'], direction=DIRECTION,
                candidates=len(candidates), candidate_sites=candidates,
                additions=budget, portfolios=len(portfolios), best_sites=chosen, baseline=str(initial),
                existing_yields=[str(x) for x in ORIGINAL_YIELDS], added_yield='1/2',
                nested_states=selected_states.tolist(), state_masses=masses.tolist(), routing_states=len(states),
                lower=str(feasible['scale']), upper=str(group_upper), throughput=float(feasible['scale'] * sum(DIRECTION)),
                evaluations=len(search['evaluated']), cut_queries=sum(x['queries'] for x in search['attempts']),
                elapsed_search_seconds=search_seconds, verified_upper_portfolios=len(portfolios),
                upper_groups=[list(group) for group in witnesses], verified_feasible_groups=len(ranks)-1,
                binding_groups=[[i for i in range(n) if mask & (1 << i)] for mask in feasible['masks']],
                random_joint_laws=trials, correlated_rank_checks=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=('smoke', 'full'))
    scale = parser.parse_args().scale
    smoke = ROOT / 'results/smoke/robust_placement.json'
    if scale == 'full' and (not smoke.exists() or not json.loads(smoke.read_text(encoding='utf-8')).get('complete')):
        parser.error('Complete the smoke study first.')
    result = run(scale)
    target = ROOT / 'results' / scale / 'robust_placement.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    if scale == 'full':
        certificate = dict(scope='heterogeneous marginal-yield robust placement on the 7-port three-bank graph',
                           candidate_sites=result['candidates'],
                           portfolio_count=result['portfolios'],
                           factories_added=result['additions'],
                           baseline_factory_marginals=result['existing_yields'],
                           added_factory_marginal=result['added_yield'],
                           nested_readiness_states=result['routing_states'],
                           lower=result['lower'], upper=result['upper'],
                           globally_optimal=result['globally_optimal'],
                           evaluated_portfolios=result['evaluations'],
                           residual_upper_portfolios=result['verified_upper_portfolios'],
                           independently_verified_coalitions=result['verified_feasible_groups'],
                           optimal_sites=result['best_sites'],
                           limiting_coalitions=result['binding_groups'],
                           exact_capacity_evaluations=result['evaluations'],
                           minimum_cut_queries=result['cut_queries'])
        certificate_path = ROOT / 'results' / scale / 'dependence_placement_certificate.json'
        certificate_path.write_text(json.dumps(certificate, indent=2) + '\n', encoding='utf-8')
    print(result['baseline'], 'to', result['lower'], 'in', result['evaluations'], 'portfolio evaluations.')
    print('Verified', result['verified_feasible_groups'], 'groups and', result['verified_upper_portfolios'], 'portfolios.')
