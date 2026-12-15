"""Compare fixed service-feasible designs on independent circuit streams."""

import argparse
from collections import Counter
from itertools import product
import json

import numpy as np

from allocation import layouts
from dependency import execute, precedence
from design import budget, reserve_curve, round_placement, top, weights
from replay import ROOT, OUT


def jobs(ports):
    circuits = {}
    for path in sorted((ROOT / 'data/compiled_arithmetic').glob('*.cliffordt.qasm')):
        for mapping in ['block', 'cyclic']:
            graph = precedence(path, mapping, ports, False)[1]
            if graph[-1] >= ports:
                circuits[path.name.split('.')[0] + '_' + mapping] = graph
    return circuits


def side_rates(ports, profile):
    return tuple(.5 if not profile else .2 if (port+profile)%2 else .8 for port in range(ports))


def stream(rates, repeat, risk, coupled, split, draw, length=30000):
    ports = len(rates)
    random = np.random.default_rng([982147, ports, split, draw])
    bits = random.random((length, ports)) < rates
    factory = (random.random((length, ports)) < rates).sum(axis=1)
    if coupled:
        factory = ports - bits.sum(axis=1)
    clock = np.maximum.accumulate(np.arange(length) * (random.random(length) >= repeat))
    survivors = np.cumsum(random.random((length, ports)) >= risk, axis=1, dtype=np.int32)
    pairs = (random.random((length, ports, 2)) >= risk).all(axis=2)
    digits = 1 << np.arange(ports, dtype=np.int64)
    return factory[clock].astype(np.int32), (bits @ digits)[clock], survivors, pairs @ digits


def indicators(graph, rates, repeat, risk, count):
    ports = len(rates)
    traffic = Counter()
    degree = np.zeros(ports)
    total = np.zeros(ports)
    for mask in graph[0]:
        edge = tuple(port for port in range(ports) if abs(mask) & (1 << port))
        if mask > 0:
            assert len(edge) == 2
            traffic[edge] += 1
            degree[list(edge)] += 1
        total[list(edge)] += 1
    single, shared, _ = weights(traffic, rates, repeat, risk)
    plan = round_placement(single, shared, count)[0]
    return plan, top(degree, count), top(total, count)


def neighbours(design, ports, limit):
    options = {design}
    for port in range(ports):
        changed = design ^ (1 << port)
        if changed.bit_count() <= limit:
            options.add(changed)
        if design & (1 << port):
            for other in range(ports):
                if not design & (1 << other):
                    options.add(changed | (1 << other))
    return options


def evaluate(circuits, profile, repeat, coupled, full):
    ports, mappings = circuits
    rates = side_rates(ports, profile)
    risk = .05
    loss = reserve_curve(ports, repeat, risk, rates=rates)
    target = .5*(loss[0]+loss[-1])
    count = budget(loss, target)
    assert 0 < count < ports // 2
    feasible = [mask for size in range(count+1) for mask in layouts(ports, size)]
    all_designs = feasible + [-1]
    assert len(feasible) == len(set(feasible))
    assert all((mask in feasible) == (2*mask.bit_count() <= ports and loss[ports-2*mask.bit_count()] <= target+1e-10)
               for mask in range(1 << ports))
    selected = [indicators(graph, rates, repeat, risk, count) for graph in mappings.values()]
    splits = []
    for split, samples in enumerate([24, 96] if full else [2, 4]):
        times = np.empty((len(mappings), len(all_designs), samples), dtype=np.int32)
        for draw in range(samples):
            inputs = stream(rates, repeat, risk, coupled, split, draw)
            for index, graph in enumerate(mappings.values()):
                for position, mask in enumerate(all_designs):
                    installed = max(0, mask)
                    state_count = ports-2*installed.bit_count() if mask >= 0 else 0
                    times[index, position, draw] = execute(*graph, state_count, installed, *inputs)
        splits.append(times)
    records = []
    for index, label in enumerate(mappings):
        scores = dict(zip(feasible, splits[0][index, :-1].sum(axis=1).tolist()))
        initial, degree, volume = selected[index]
        candidates = neighbours(initial, ports, count)
        assert candidates <= scores.keys()
        ordering = lambda mask: (scores[mask], mask != initial, mask)
        refined = min(candidates, key=ordering)
        trained = min(feasible, key=ordering)
        empirical = feasible[int(splits[1][index, :-1].sum(axis=1).argmin())]
        policies = dict(states=0, degree=degree, volume=volume, analytic=initial, local=refined,
                        search=trained, best=empirical, immediate=-1)
        assert all(mask in scores for name, mask in policies.items() if name != 'immediate')
        records.append(dict(ports=ports, name=label, profile=profile, repeat=repeat, coupled=coupled,
                            count=count, loss=loss, target=target, masks=all_designs, candidates=len(candidates),
                            policy=policies, training=splits[0][index].tolist(), test=splits[1][index].tolist()))
    return records


def contrasts(records, full):
    random = np.random.default_rng(381599)
    samples = 3000 if full else 50
    replicates = len(records[0]['test'][0])
    drawn = {ports: random.integers(replicates, size=(samples, replicates)) for ports in [4, 8]}
    estimates = []
    for row in records:
        times = np.array(row['test'], dtype=float)
        selected = {key:times[row['masks'].index(mask)] for key, mask in row['policy'].items()}
        selected['uniform'] = times[[index for index, mask in enumerate(row['masks'])
                                     if mask >= 0 and mask.bit_count() == row['count']]].mean(axis=0)
        means = {key:np.r_[durations.mean(), durations[drawn[row['ports']]].mean(axis=1)]
                 for key, durations in selected.items()}
        pairs = [('states', 'immediate'), ('uniform', 'states'), ('degree', 'states'), ('volume', 'states'),
                 ('analytic', 'states'), ('local', 'states'), ('search', 'states'), ('best', 'states'),
                 ('analytic', 'degree'), ('local', 'degree'), ('local', 'volume'), ('local', 'analytic'),
                 ('local', 'uniform'), ('local', 'search'), ('local', 'immediate')]
        result = {first+'_vs_'+second:100*(1-means[first]/means[second]) for first, second in pairs}
        for key in ('analytic','local','search','degree'):
            result[key+'_regret'] = 100*(means[key]/means['best']-1)
        estimates.append(result)
    summary = {}
    for label, subset in [('all', records), ('equal', [row for row in records if not row['profile']]),
                          ('unequal', [row for row in records if row['profile']]),
                          ('fresh', [row for row in records if not row['repeat']]),
                          ('persistent', [row for row in records if row['repeat']])]:
        if not subset:
            continue
        chosen = {id(row) for row in subset}
        subset_values = [estimates[index] for index, row in enumerate(records) if id(row) in chosen]
        summary[label] = {}
        for key in estimates[0]:
            values = np.array([entry[key] for entry in subset_values])
            mean = values.mean(axis=0)
            item = dict(mean=float(mean[0]), wins=int((values[:, 0] > 0).sum()), cells=len(values),
                        minimum=float(values[:, 0].min()), maximum=float(values[:, 0].max()))
            if 'best' not in key and 'regret' not in key:
                item['interval'] = np.quantile(mean[1:], [.025, .975]).tolist()
            summary[label][key] = item
        print(label, len(subset), {key:round(entry['mean'], 3) for key, entry in summary[label].items()}, flush=True)
    return summary


def run(full):
    records = []
    for ports in [4, 8]:
        mappings = jobs(ports)
        if not full:
            mappings = dict(list(mappings.items())[:2])
        for profile, repeat, coupled in product(range(3) if full else [0,1], [0., .75], [False, True] if full else [True]):
            rows = evaluate((ports, mappings), profile, repeat, coupled, full)
            records.extend(rows)
            print(ports, profile, repeat, coupled, 'slots', rows[0]['count'], 'feasible', len(rows[0]['masks'])-1, flush=True)
    assert not full or len(records) == 168
    return dict(verified=True, records=records, summary=contrasts(records, full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'heldout_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT / f'heldout_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
