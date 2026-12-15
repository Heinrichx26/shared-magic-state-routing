"""Paired circuit replays with one-slot storage at the hub and at the destinations."""

import argparse
from itertools import combinations
import json

import numpy as np
from numba import njit

from distributed import compile_layers, complete
from network import Hub, graph, independent
from replay import priorities, ROOT, OUT


POLICIES = ['immediate', 'states', 'fixed_pairs', 'fixed_split', 'pooled_pairs', 'pooled_split', 'all_spokes']


def phase_layers(ports, layout):
    generator = np.random.default_rng([1587, ports])
    layers = []
    for step in range(8):
        order = np.roll(np.arange(ports), step % 2) if layout == 'ring' else generator.permutation(ports)
        pairs = [(int(first), int(second)) for first, second in order.reshape(-1, 2)]
        remote = [(1 << first) | (1 << second) for first, second in pairs]
        injections = [-(1 << second) for first, second in pairs]
        layers.extend([remote, injections, remote, [0] * len(pairs)])
    return np.asarray(layers, dtype=np.int64)


def workloads(ports):
    jobs = {}
    if ports <= 8:
        for path in sorted((ROOT / 'data/compiled_arithmetic').glob('*.cliffordt.qasm')):
            for mapping in ['block', 'cyclic']:
                layers, record = compile_layers(path, mapping, ports)
                if record['qubits'] >= ports:
                    jobs[path.stem.split('.')[0] + '_' + mapping] = layers
    for layout in ['ring', 'random']:
        jobs['phase_' + layout] = phase_layers(ports, layout)
    return jobs


@njit(cache=True)
def weight(bits):
    count = 0
    while bits:
        count += 1
        bits &= bits - 1
    return count


@njit(cache=True)
def dispatch(schedule, ports, state_slots, pair_slots, supply, ready, surviving, pair_ok, installed):
    time = stock = held = grants = remote = consumed = waits = 0
    for layer in schedule:
        pending = layer.copy()
        while True:
            if time >= len(supply):
                raise ValueError('Insufficient stream length')
            assert 0 <= stock <= state_slots and weight(held) <= pair_slots
            old = int(surviving[time, stock - 1]) if stock else 0
            previous = held & pair_ok[time]
            active = previous | ready[time]
            fresh = supply[time]
            for index in range(len(pending)):
                need = pending[index]
                if need > 0 and need & active == need:
                    active ^= need
                    pending[index] = 0
                    remote += 1
            requests = 0
            for task in pending:
                if task < 0:
                    requests |= -task
            eligible = requests & active
            issued = 0
            while eligible and old + fresh:
                bit = eligible & -eligible
                eligible ^= bit
                active ^= bit
                issued |= bit
                grants += 1
                if old:
                    old -= 1
                else:
                    fresh -= 1
            for index in range(len(pending)):
                if pending[index] < 0 and (-pending[index]) & issued:
                    issued ^= -pending[index]
                    pending[index] = 0
            assert issued == 0
            used = (previous | ready[time]) ^ active
            consumed += weight(used)
            stock = min(fresh, state_slots)
            free = ready[time] & (~used | previous) & installed
            held = 0
            if pair_slots and weight(installed) == pair_slots:
                held = free
            elif pair_slots:
                requested = 0
                for task in pending:
                    requested |= abs(task)
                for candidates in (free & requested, free & ~requested):
                    for offset in range(ports):
                        if weight(held) == pair_slots:
                            break
                        held |= candidates & (1 << ((offset + time) % ports))
            assert weight(held) <= pair_slots and held & ~ready[time] == 0 and held & ~installed == 0
            time += 1
            if not np.any(pending):
                break
            waits += 1
    assert consumed == grants + 2 * remote and time == len(schedule) + waits
    return time, grants, remote


def trace(ports, model, replicate, length):
    random = np.random.default_rng([64991, ports, model, replicate])
    masks = random.integers(1 << ports, size=length, dtype=np.int64)
    links = random.integers(1 << ports, size=length, dtype=np.int64) if model == 0 else (1 << ports) - 1 - masks
    if model == 2:
        drawn = np.maximum.accumulate(np.arange(length) * (random.random(length) >= .75))
        masks, links = masks[drawn], links[drawn]
    supply = np.array([int(value).bit_count() for value in masks], dtype=np.int32)
    return masks, supply, links, random.random((length, ports)), random.random((length, ports, 2))


def layouts(ports, count):
    if ports <= 8:
        return [sum(1 << port for port in selection) for selection in combinations(range(ports), count)]
    return [sum(1 << ((start + offset) % ports) for offset in range(count)) for start in range(ports)]


def effects(means):
    return np.concatenate([100 * (1 - means / means[:, :1]),
                           100 * (means[:, 1:2] - means[:, 2:4]) / means[:, :1]], axis=1)


def compare(rows, full):
    random = np.random.default_rng(18721)
    totals = []
    for group in sorted({row['group'] for row in rows}):
        for model in range(3):
            for failure in (0., .05):
                cases = [row for row in rows if (row['group'], row['model'], row['failure']) == (group, model, failure)]
                values = np.asarray([row['times'] for row in cases], dtype=float)
                means = values.mean(axis=1)
                ratios = effects(means)
                draws = np.zeros((3000 if full else 30, ratios.shape[1]))
                indices = {ports: random.integers(values.shape[1], size=(len(draws), values.shape[1]))
                           for ports in sorted({row['ports'] for row in cases})}
                for row, times in zip(cases, values):
                    block = times[indices[row['ports']]].mean(axis=1)
                    draws += effects(block) / len(cases)
                interval = np.quantile(draws, [.025, .975], axis=0).T.tolist()
                totals.append(dict(group=group, model=model, failure=failure, cells=len(cases),
                                   reduction=ratios.mean(axis=0).tolist(), interval=interval,
                                   wins=(ratios > 0).sum(axis=0).tolist(), losses=(ratios < 0).sum(axis=0).tolist()))
                print(group, model, failure, 'vs immediate and paired contrasts', np.round(ratios.mean(axis=0), 3), flush=True)
    return totals


def run(full):
    rows = []
    hub = Hub(graph(4, 'pool'), independent([.5] * 4), independent([.5] * 4))
    rules = priorities(hub, np.zeros(16))
    for ports in ([4, 8, 16, 32] if full else [4, 32]):
        jobs = workloads(ports)
        for name, schedule in jobs.items():
            if name.startswith('phase_'):
                assert int((schedule > 0).sum()) == ports * 8
                assert int((schedule < 0).sum()) == ports * 4
                assert max(int(mask).bit_length() for mask in schedule.ravel()) == ports
        full_mask = (1 << ports) - 1
        budgets = [(0, 0), (ports, 0), (0, ports // 2), (ports // 2, ports // 4),
                   (0, ports // 2), (ports // 2, ports // 4), (0, ports)]
        assert [states + 2 * pairs for states, pairs in budgets] == [0, ports, ports, ports, ports, ports, 2 * ports]
        placements = [layouts(ports, count) if index in (2, 3) else [full_mask]
                      for index, (_, count) in enumerate(budgets)]
        for model in range(3):
            results = {(failure, name): [] for failure in (0., .05) for name in jobs}
            layout_totals = {key: [np.zeros(len(choices), dtype=np.int64) for choices in placements] for key in results}
            for replicate in range(48 if full else 3):
                masks, supply, links, states, pairs = trace(ports, model, replicate, 18000 if ports <= 8 else 2500)
                for failure in (0., .05):
                    surviving = np.cumsum(states >= failure, axis=1, dtype=np.int32)
                    intact = ((pairs >= failure).all(axis=2) @ (1 << np.arange(ports, dtype=np.int64)))
                    for name, schedule in jobs.items():
                        times = []
                        for index, (state_budget, pair_budget) in enumerate(budgets):
                            clock = []
                            for installed in placements[index]:
                                duration, injected, remote = dispatch(schedule, ports, state_budget, pair_budget,
                                                                      supply, links, surviving, intact, installed)
                                assert injected == int((schedule < 0).sum()) and remote == int((schedule > 0).sum())
                                clock.append(duration)
                            layout_totals[failure, name][index] += clock
                            times.append(sum(clock) / len(clock))
                        if ports == 4 and not failure:
                            for position, rule in [(0, 0), (1, 2)]:
                                assert complete(schedule, rules[rule], masks, links)[0] == times[position]
                        if failure:
                            assert times[0] == results[0., name][-1][0]
                        results[failure, name].append(times)
            for (failure, name), times in results.items():
                assert np.allclose([values.mean() for values in layout_totals[failure, name]],
                                   np.asarray(times).sum(axis=0), rtol=0, atol=1e-7)
                rows.append(dict(ports=ports, model=model, failure=failure, name=name, times=times,
                                 layout_totals=[values.tolist() for values in layout_totals[failure, name]],
                                 group='phase' if name.startswith('phase_') else 'arithmetic'))
    return dict(verified=True, policies=POLICIES, metrics=POLICIES + ['pairs_minus_states', 'split_minus_states'],
                models=['independent', 'complementary', 'persistent'],
                records=rows, aggregate=compare(rows, full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'allocation_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT / f'allocation_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
