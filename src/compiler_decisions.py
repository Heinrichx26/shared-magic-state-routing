"""Factory-site decisions on a compiled liblsqecc layout under four descriptions of supply."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
import time

import numpy as np

from bank_transport import transport
from compiler_layouts import parse_layout, projected_fabric
from placement import add_factory
from routing import route
from summarize import ROOT


LAYOUT = 'core4by4layout.txt'
DENOMINATOR = 4096
ACCEPT = (0.89334, 0.10614)


def build_tables():
    rows, tiles, programs, regions = parse_layout(ROOT / 'data' / 'compiler_layouts' / LAYOUT)
    base, _ = projected_fabric(tiles, programs, regions)
    ports = len(base.terminals)
    groups = [mask for mask in range(1, 1 << ports)]
    weights = np.array([[(mask >> port) & 1 for port in range(ports)] for mask in groups], dtype=np.int64)
    sites = list(base.tiles)
    portfolios = [(first, second) for first in range(len(sites)) for second in range(len(sites)) if first != second]
    patterns = np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.int64)
    unique = {}
    index = np.zeros((len(portfolios), len(groups)), dtype=np.int64)
    for number, (first, second) in enumerate(portfolios):
        fabric = add_factory(add_factory(base, sites[first]), sites[second])
        arguments = fabric.arguments()
        table = np.zeros((len(groups), 8, 8), dtype=np.int64)
        for left, upper in enumerate(patterns):
            for right, lower in enumerate(patterns):
                ready = np.array([upper[0], upper[1], lower[0], lower[1], upper[2], lower[2]], dtype=np.int64)
                for group in range(len(groups)):
                    selected, _ = route(*arguments, ready, weights[group])
                    table[group, left, right] = selected.sum()
        for group in range(len(groups)):
            key = table[group].tobytes()
            if key not in unique:
                unique[key] = len(unique)
            index[number, group] = unique[key]
    costs = np.zeros((len(unique), 8, 8), dtype=np.int64)
    for key, value in unique.items():
        costs[value] = np.frombuffer(key, dtype=np.int64).reshape(8, 8)
    return dict(ports=ports, groups=weights, portfolios=portfolios, sites=[list(site) for site in sites],
                index=index, costs=costs, patterns=patterns)


def integer_law(probabilities):
    scaled = np.asarray(probabilities, dtype=float) * DENOMINATOR
    masses = np.floor(scaled).astype(np.int64)
    order = np.argsort(-(scaled - masses), kind='mergesort')
    masses[order[:DENOMINATOR - masses.sum()]] += 1
    return masses


def bank_law(generator, family, patterns):
    if family == 'common rate':
        weight = generator.uniform(.2, .8)
        law = np.zeros(8)
        for share, rate in ((weight, ACCEPT[0]), (1 - weight, ACCEPT[1])):
            law += share * np.prod(np.where(patterns == 1, rate, 1 - rate), axis=1)
    elif family == 'alternating':
        yields = generator.uniform(.15, .3, size=3)
        law = np.zeros(8)
        for member in range(3):
            law[4 >> member] = yields[member]
        law[0] = 1 - law.sum()
    elif family == 'generic':
        law = generator.dirichlet(np.full(8, .5))
    else:
        yields = generator.uniform(.2, .8, size=3)
        law = np.prod(np.where(patterns == 1, yields, 1 - yields), axis=1)
    return integer_law(law)


def evaluate(arguments):
    tables, seed, families, profile = arguments
    generator = np.random.default_rng(seed)
    patterns = tables['patterns']
    upper = bank_law(generator, families[0], patterns)
    lower = bank_law(generator, families[1], patterns)
    ports = tables['ports']
    demand = np.ones(ports, dtype=np.int64)
    if profile == 'hotspot':
        demand[generator.choice(ports, size=2, replace=False)] = 3
    load = tables['groups'] @ demand
    bank_value = np.array([transport(cost, upper, lower)[0] for cost in tables['costs']], dtype=float) / DENOMINATOR
    product_value = np.einsum('kab,a,b->k', tables['costs'], upper, lower) / DENOMINATOR ** 2
    yields_upper = patterns.T @ upper / DENOMINATOR
    yields_lower = patterns.T @ lower / DENOMINATOR
    yields = np.array([yields_upper[0], yields_upper[1], yields_lower[0], yields_lower[1], yields_upper[2], yields_lower[2]])
    order = np.argsort(-yields, kind='mergesort')
    levels = np.append(yields[order], 0.)
    prefix_left = np.zeros(6, dtype=np.int64); prefix_right = np.zeros(6, dtype=np.int64)
    ready = np.zeros(6, dtype=np.int64)
    for step, output in enumerate(order):
        ready[output] = 1
        prefix_left[step] = ready[0] * 4 + ready[1] * 2 + ready[4]
        prefix_right[step] = ready[2] * 4 + ready[3] * 2 + ready[5]
    steps = levels[:-1] - levels[1:]
    marginal_value = (tables['costs'][:, prefix_left, prefix_right] * steps).sum(axis=1)
    results = {}
    for name, value in (('bank', bank_value), ('product', product_value), ('marginal', marginal_value)):
        results[name] = (value[tables['index']] / load).min(axis=1)
    certified = results['bank']
    best = certified.max()
    record = dict(seed=seed, families=list(families), profile=profile, best_bank=float(best))
    for name in ('bank', 'product', 'marginal', 'rate'):
        if name == 'rate':
            chosen = np.arange(len(certified))
        else:
            score = results[name]
            chosen = np.flatnonzero(score >= score.max() - 1e-12)
        values = certified[chosen]
        record[name] = dict(ties=int(len(chosen)), mean_certified=float(values.mean()), worst_certified=float(values.min()),
                            mean_time_increase_pct=float(100 * np.mean(best / values - 1)),
                            worst_time_increase_pct=float(100 * (best / values.min() - 1)),
                            optimal_share=float(np.mean(values >= best - 1e-12)))
    record['product_estimate_at_choice'] = float(results['product'].max())
    return record


def run(scale):
    start = time.time()
    tables = build_tables()
    built = time.time() - start
    families = ('common rate', 'alternating', 'generic', 'independent')
    count = 8 if scale == 'smoke' else 400
    generator = np.random.default_rng(20261210)
    tasks = []
    for instance in range(count):
        pair = tuple(families[value] for value in generator.integers(len(families), size=2))
        profile = 'uniform' if instance % 2 == 0 else 'hotspot'
        tasks.append((tables, 5_000_000 + instance, pair, profile))
    workers = max(1, min(len(tasks), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(evaluate, tasks, chunksize=max(1, len(tasks) // (4 * workers))))
    return dict(scale=scale, layout=LAYOUT, ports=tables['ports'], candidate_sites=len(tables['sites']),
                portfolios=len(tables['portfolios']), port_groups=len(tables['groups']),
                distinct_rank_tables=int(len(tables['costs'])), table_seconds=built,
                total_seconds=time.time() - start, denominator=DENOMINATOR, records=records)


def summarize(outcome):
    summary = {}
    for name in ('rate', 'marginal', 'product', 'bank'):
        increase = np.array([record[name]['mean_time_increase_pct'] for record in outcome['records']])
        worst = np.array([record[name]['worst_time_increase_pct'] for record in outcome['records']])
        optimal = np.array([record[name]['optimal_share'] for record in outcome['records']])
        summary[name] = dict(mean_increase=float(increase.mean()), median_increase=float(np.median(increase)),
                             p90_increase=float(np.quantile(increase, .9)), max_worst=float(worst.max()),
                             instances_with_loss=int(np.sum(increase > 1e-9)), mean_optimal_share=float(optimal.mean()))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke', 'full'))
    options = parser.parse_args()
    outcome = run(options.scale)
    outcome['summary'] = summarize(outcome)
    target = ROOT / 'results' / options.scale / 'compiler_decisions.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(outcome, indent=1) + '\n', encoding='utf-8')
    print(options.scale, 'tables', outcome['distinct_rank_tables'], 'seconds', round(outcome['total_seconds'], 1))
    print(json.dumps(outcome['summary'], indent=1))
