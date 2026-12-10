"""Queue replay of product-law and bank-record site choices on the compiled layout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from bank_transport import transport
from compiler_decisions import DENOMINATOR, bank_law, build_tables
from compiler_layouts import parse_layout, projected_fabric
from placement import add_factory
from routing import route
from summarize import ROOT


def fabric_for(tables, portfolio):
    rows, tiles, programs, regions = parse_layout(ROOT / 'data' / 'compiler_layouts' / 'core4by4layout.txt')
    base, _ = projected_fabric(tiles, programs, regions)
    first, second = tables['portfolios'][portfolio]
    return add_factory(add_factory(base, tuple(tables['sites'][first])), tuple(tables['sites'][second]))


def certified(tables, upper, lower, load):
    values = np.array([transport(cost, upper, lower)[0] for cost in tables['costs']], dtype=float) / DENOMINATOR
    return values[tables['index']] / load


def simulate(arguments):
    tables, portfolio, coupling, demand, rate, epochs, seed = arguments
    generator = np.random.default_rng(seed)
    fabric = fabric_for(tables, portfolio)
    parameters = fabric.arguments()
    patterns = tables['patterns']
    flat = coupling.ravel() / coupling.sum()
    draws = generator.choice(64, size=epochs, p=flat)
    arrivals = generator.poisson(rate * demand, size=(epochs, len(demand)))
    queue = np.zeros(len(demand), dtype=np.int64)
    for epoch in range(epochs):
        queue += arrivals[epoch]
        upper, lower = patterns[draws[epoch] // 8], patterns[draws[epoch] % 8]
        ready = np.array([upper[0], upper[1], lower[0], lower[1], upper[2], lower[2]], dtype=np.int64)
        selected, _ = route(*parameters, ready, queue)
        queue -= selected
    return int(queue.sum())


def run(scale):
    tables = build_tables()
    source = json.loads((ROOT / 'results' / 'full' / 'compiler_decisions.json').read_bytes())
    records = sorted(source['records'], key=lambda record: -record['product']['worst_time_increase_pct'])
    count, epochs, replications = (2, 4096, 2) if scale == 'smoke' else (12, 65536, 4)
    tasks, cases = [], []
    for record in records[:count]:
        generator = np.random.default_rng(record['seed'])
        upper = bank_law(generator, record['families'][0], tables['patterns'])
        lower = bank_law(generator, record['families'][1], tables['patterns'])
        demand = np.ones(tables['ports'], dtype=np.int64)
        if record['profile'] == 'hotspot':
            demand[generator.choice(tables['ports'], size=2, replace=False)] = 3
        load = tables['groups'] @ demand
        guarantee = certified(tables, upper, lower, load)
        product = (np.einsum('kab,a,b->k', tables['costs'], upper, lower) / DENOMINATOR ** 2)[tables['index']] / load
        product_score = product.min(axis=1)
        tied = np.flatnonzero(product_score >= product_score.max() - 1e-12)
        weak = int(tied[np.argmin(guarantee.min(axis=1)[tied])])
        strong = int(np.argmax(guarantee.min(axis=1)))
        limiting = int(np.argmin(guarantee[weak]))
        _, coupling, _, _ = transport(tables['costs'][tables['index'][weak, limiting]], upper, lower)
        low, high = float(guarantee[weak].min()), float(guarantee[strong].min())
        rate = (low + high) / 2
        excess = (rate - low) * float(load[limiting])
        case = dict(seed=record['seed'], families=record['families'], profile=record['profile'], weak=weak, strong=strong,
                    weak_guarantee=low, strong_guarantee=high, load_factor=rate, predicted_growth=excess * epochs,
                    product_ties=int(len(tied)))
        cases.append(case)
        for replication in range(replications):
            for design in (weak, strong):
                tasks.append((tables, design, coupling, demand, rate, epochs, 900_000 + 1000 * len(cases) + replication))
    workers = max(1, min(len(tasks), (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        outcomes = list(pool.map(simulate, tasks))
    position = 0
    for case in cases:
        weak_values, strong_values = [], []
        for replication in range(replications):
            weak_values.append(outcomes[position]); strong_values.append(outcomes[position + 1]); position += 2
        case.update(weak_backlog=weak_values, strong_backlog=strong_values)
    return dict(scale=scale, epochs=epochs, replications=replications, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke', 'full'))
    options = parser.parse_args()
    outcome = run(options.scale)
    target = ROOT / 'results' / options.scale / 'compiler_queues.json'
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(outcome, indent=1) + '\n', encoding='utf-8')
    for case in outcome['cases']:
        print(case['families'], case['profile'], round(case['weak_guarantee'], 4), round(case['strong_guarantee'], 4),
              round(case['predicted_growth'], 1), np.median(case['weak_backlog']), np.median(case['strong_backlog']))
