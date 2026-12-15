"""Deployment-level rate uncertainty with disjoint calibration and test samples."""

import argparse
import json

import numpy as np

from design import budget, reserve_curve
from heldout import indicators, jobs, stream
from dependency import execute
from replay import OUT


def parity_graph(ports, ring):
    random = np.random.default_rng(516092)
    parents = []
    previous = [-1]*ports
    masks = []
    for step in range(8):
        order = np.roll(np.arange(ports), step % 2) if ring else random.permutation(ports)
        for first, second in order.reshape(-1, 2).tolist():
            for wires in ((first, second), (second,), (first, second)):
                parents.append(sorted({previous[wire] for wire in wires if previous[wire] >= 0}))
                for wire in wires:
                    previous[wire] = len(masks)
                masks.append((1 << first) | (1 << second) if len(wires) == 2 else -(1 << second))
    children = [[] for _ in masks]
    for index, group in enumerate(parents):
        for parent in group:
            children[parent].append(index)
    assert len(masks) == 12*ports
    return (np.array(masks, dtype=np.int64), np.array([len(group) for group in parents], dtype=np.int32),
            np.cumsum([0]+[len(group) for group in children], dtype=np.int32),
            np.array([child for group in children for child in group], dtype=np.int32), ports)


def deploy(ports, graphs, trial, full):
    random = np.random.default_rng([83729, ports, trial])
    lower = random.uniform(.2, .5, ports//2)
    rates = tuple(random.permutation(np.r_[lower, 1-lower]).tolist())
    samples = random.random((32, ports)) < rates
    estimated = ((samples.sum(axis=0)+1)/34).tolist()
    repeat, risk = .75, .05
    loss = reserve_curve(ports, repeat, risk, rates=rates)
    count = budget(loss, .5*(loss[0]+loss[-1]))
    assert 0 < count < ports//2
    policies = []
    for graph in graphs.values():
        analytic, degree, _ = indicators(graph, rates, repeat, risk, count)
        noisy = indicators(graph, estimated, repeat, risk, count)[0]
        equal = indicators(graph, [.5]*ports, repeat, risk, count)[0]
        assert all(mask.bit_count() == count for mask in [noisy, degree, analytic, equal])
        policies.append([degree, equal, noisy, analytic])
    clocks = []
    for draw in range(24 if full else 2):
        inputs = stream(rates, repeat, risk, True, 50+trial, draw, 30000 if ports == 8 else 3200)
        clocks.append([[execute(*graph, ports-2*count, mask, *inputs) for mask in designs]
                       for graph, designs in zip(graphs.values(), policies)])
    average = np.mean(clocks, axis=0)
    return dict(ports=ports, trial=trial, rates=rates, estimated=estimated, count=count,
                circuits=list(graphs), policies=policies, times=clocks,
                change=(100*(1-average[:, 1:]/average[:, :1])).mean(axis=0).tolist())


def run(full):
    random = np.random.default_rng(518064)
    results, summaries = [], []
    for ports in [8, 32]:
        graphs = jobs(ports) if ports == 8 else {label:parity_graph(ports, label == 'ring') for label in ['ring','random']}
        records = [deploy(ports, graphs, trial, full) for trial in range(48 if full else 3)]
        change = np.array([row['change'] for row in records])
        resampled = change[random.integers(len(records), size=(3000, len(records)))].mean(axis=1)
        interval = np.quantile(resampled, [.025, .975], axis=0).T
        print('Deployment', ports, change.mean(axis=0), 'interval', interval, 'positive', (change>0).sum(axis=0), flush=True)
        summaries.append(dict(ports=ports, mean=change.mean(axis=0).tolist(), interval=interval.tolist()))
        results.extend(records)
    return dict(verified=True, policies=['degree','equal','estimated','known'], records=results, summary=summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'calibration_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT / f'calibration_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
