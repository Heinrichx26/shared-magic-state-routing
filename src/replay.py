"""Causal scheduling of independent Clifford+T jobs sharing a teleportation switch."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from network import Hub, graph, independent, matches, transport


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
MODES = ['fresh', 'lag', 'greedy', 'product', 'robust']


def jobs():
    masks = []
    for path in sorted((ROOT / 'data/compiled_arithmetic').glob('*.qasm')):
        idle = [0]
        count = 0
        for line in path.read_text(encoding='utf-8').splitlines():
            name = line.split()[0]
            if name in ('OPENQASM', 'include', 'creg', 'qreg', 'barrier'):
                continue
            if name in ('t', 'tdg'):
                count += 1
                idle.append(0)
            else:
                assert name in ('s', 'sdg', 'x', 'cx', 'h', 'measure')
                idle[-1] += 1
        assert idle[-1] > 0 and count > 0
        masks.append((path.name.split('.')[0], count, idle))
    return masks


def priorities(hub, bias):
    size = hub.size
    product_bias = np.zeros(size)
    for _ in range(100):
        change, _ = hub.backup(product_bias, np.outer(hub.factory, hub.link))
        difference = np.ptp(change - product_bias)
        product_bias = change - change[0]
        if difference < 1e-11:
            break
    rules = np.zeros((len(MODES), size, size, size, 2), dtype=np.int32)
    for stored, fresh, active in hub.states:
        actions = matches(hub.edges, stored, fresh, active)
        best = [None] * len(MODES)
        for served, previous, new in actions:
            saved = fresh ^ new
            grants = served.bit_count()
            for index, value in enumerate((None, None, None, product_bias, bias)):
                if index == 0 and previous or index == 1 and new:
                    continue
                score = round(grants + (0 if value is None else value[saved]), 7)
                key = (score, grants, previous.bit_count(), -served, -new)
                if best[index] is None or best[index] < key:
                    best[index] = key
                    rules[index, stored, fresh, active] = served, 0 if index == 0 else saved
    return rules


def worst_policy(hub, rule):
    actions = rule.reshape(-1, 2)
    reward = np.array([int(mask).bit_count() for mask in actions[:, 0]])
    value = np.zeros(hub.size)
    for _ in range(180):
        returns = (reward + value[actions[:, 1]]).reshape((hub.size,) * 3)
        updated = np.array([transport(cost, hub.factory, hub.link)[0] for cost in returns])
        bounds = updated - value
        if np.ptp(bounds) < 1e-8:
            return [float(bounds.min()), float(bounds.max())]
        value = updated - updated[0]
    raise ValueError('Policy span exceeded tolerance')


@njit(cache=True)
def execute(rule, arrivals, links, gaps, local, copies):
    width = len(gaps)
    old = 0
    completed = np.zeros(width, dtype=np.int32)
    positions = np.zeros(width, dtype=np.int32)
    release = np.zeros(width, dtype=np.int32)
    finish = np.zeros(width, dtype=np.int32)
    for port in range(width):
        release[port] = (gaps[port, 0] * local + 9) // 10
    saved_use, grants = 0, 0
    for epoch in range(len(arrivals)):
        active = 0
        for port in range(width):
            if release[port] <= epoch and completed[port] < copies:
                active |= 1 << port
        new = arrivals[epoch]
        sent, residual = rule[old, new, links[epoch] & active]
        fresh_used = 0
        for port in range(width):
            fresh_used += ((new ^ residual) >> port) & 1
            if sent & (1 << port):
                grants += 1
                positions[port] += 1
                delay = (gaps[port, positions[port]] * local + 9) // 10
                release[port] = epoch + 1 + delay
                if positions[port] == gaps.shape[1] - 1:
                    completed[port] += 1
                    finish[port] = release[port]
                    positions[port] = 0
                    release[port] += (gaps[port, 0] * local + 9) // 10
        saved_use += fresh_used
        old = residual
        if completed.min() == copies:
            return finish.max(), grants, grants - saved_use
    raise ValueError('Trace exhausted')


def offline(edges, arrivals, links):
    width = len(edges)
    size = width * len(arrivals)
    rows, columns = [], []
    for epoch, ready in enumerate(links):
        for port, neighbors in enumerate(edges):
            if not ready & (1 << port):
                continue
            for previous in range(max(epoch - 1, 0), epoch + 1):
                available = int(arrivals[previous]) & neighbors
                while available:
                    bit = available & -available
                    rows.append(epoch * width + port)
                    columns.append(previous * width + bit.bit_length() - 1)
                    available ^= bit
    network = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(size, size))
    return int((maximum_bipartite_matching(network) >= 0).sum())


@njit(cache=True)
def total(rule, arrivals, links):
    served, old = 0, 0
    for epoch in range(len(links)):
        current, old = rule[old, arrivals[epoch], links[epoch]]
        while current:
            served += 1
            current &= current - 1
    return served


def stream(hub, key, name, length):
    generator = np.random.default_rng(key)
    product_law = np.outer(hub.factory, hub.link)
    share = {'independent': 0, 'mixed': .5, 'adverse': 1, 'persistent': .5}[name]
    law = (1 - share) * product_law + share * hub.adverse
    events = np.searchsorted(law.ravel().cumsum(), generator.random(length), side='right')
    if name == 'persistent':
        redraw = generator.random(length) >= .75
        events = events[np.maximum.accumulate(np.arange(length) * redraw)]
    return events // hub.size, events % hub.size


def run(full):
    scenarios = json.loads((OUT / 'certificate_full.json').read_bytes())['cases']
    workloads = jobs()
    result = dict(methods=MODES, circuits=[(name, count, sum(idle)) for name, count, idle in workloads],
                  policies=[], timed=[], saturation=[])
    repeats = 48 if full else 3
    length = 256 if full else 32
    for number, row in enumerate(scenarios):
        if row['width'] != 4 or (not full and number != 45):
            continue
        hub = Hub(graph(4, row['topology']), *[independent(probs) for probs in row['probs']])
        rules = priorities(hub, np.array(row['bias']))
        bounds = [worst_policy(hub, rule) for rule in rules]
        assert abs(bounds[0][0] - hub.immediate) < 1e-7
        assert abs(bounds[1][0] - hub.product) < 1e-7
        assert abs(bounds[-1][0] - row['lower']) < 2e-7
        result['policies'].append(dict(number=number, bounds=bounds))
        print('policy', number, row['topology'], [round(pair[0], 5) for pair in bounds], flush=True)
        for model_index, model in enumerate(['independent', 'mixed', 'adverse', 'persistent']):
            offsets, records = {}, []
            for run_id in range(repeats):
                source, ready = stream(hub, [20261214, number, model_index, run_id], model, 12000)
                best = offline(hub.edges, source[:length], ready[:length])
                actual = [int(total(rule, source[:length], ready[:length])) for rule in rules]
                assert max(actual) <= best
                records.append(actual + [best])
                if row['seed'] not in [0, 1]:
                    continue
                for label, count, idle in workloads:
                    gaps = np.tile(np.array(idle, dtype=np.int32), (4, 1))
                    for local in ([1, 10] if full else [1]):
                        clock = []
                        for index, rule in enumerate(rules):
                            duration, served, saved = execute(rule, source, ready, gaps, local, 2)
                            assert served == count * 8
                            if index:
                                assert 0 <= saved <= served
                            clock.append(int(duration))
                        offsets.setdefault((label, local), []).append(clock)
            result['saturation'].append(dict(number=number, model=model, duration=length, counts=records))
            for (label, local), observations in offsets.items():
                result['timed'].append(dict(number=number, model=model, circuit=label, local=local,
                                            observations=observations))
    result['verified'] = True
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'replay_smoke.json').read_bytes())['verified']
    payload = run(mode == 'full')
    (OUT / f'replay_{mode}.json').write_text(json.dumps(payload, separators=(',', ':')), encoding='utf-8')
    for model in ['independent', 'mixed', 'adverse', 'persistent']:
        times = np.array([np.mean(row['observations'], axis=0) for row in payload['timed'] if row['model'] == model])
        print(model, np.round(100 * (1 - times[:, -1:] / times).mean(axis=0), 3))
