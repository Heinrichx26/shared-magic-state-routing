"""Paired placement contrasts without implicit global layer barriers."""

import argparse
import json
import re

import numpy as np
from numba import njit

from allocation import dispatch, layouts, trace, weight
from distributed import compile_layers
from replay import ROOT, OUT


def precedence(path, mapping, ports, layered):
    schedule, metadata = compile_layers(path, mapping, ports)
    width = metadata['qubits']
    previous = [set() for unused in range(width)]
    parents, masks, depths = [], [], []
    for line in path.read_text(encoding='utf-8').splitlines():
        gate = line.split()[0]
        if gate in ('OPENQASM', 'include', 'qreg', 'creg'):
            continue
        wires = [int(token) for token in re.findall(r'q\[(\d+)\]', line)]
        assert wires
        required = set().union(*(previous[wire] for wire in wires))
        if gate == 'barrier':
            for wire in wires:
                previous[wire] = required
            continue
        for wire in wires:
            previous[wire] = {len(masks)}
        modules = {wire % ports if mapping == 'cyclic' else ports * wire // width for wire in wires}
        mask = sum(1 << port for port in modules)
        masks.append(mask if len(modules) > 1 else -mask if gate in ('t', 'tdg') else 0)
        depths.append(1 + max((depths[parent] for parent in required), default=-1))
        parents.append(required)
    assert len(masks) == metadata['gates'] and max(depths) + 1 == len(schedule)
    if layered:
        levels = [set() for level in range(len(schedule))]
        for index, depth in enumerate(depths):
            levels[depth].add(index)
        parents = [levels[depth - 1] if depth else set() for depth in depths]
    degrees = np.asarray([len(group) for group in parents], dtype=np.int32)
    children = [[] for mask in masks]
    for index, group in enumerate(parents):
        for parent in sorted(group):
            children[parent].append(index)
    boundaries = np.cumsum([0] + [len(group) for group in children], dtype=np.int32)
    targets = np.array([index for group in children for index in group], dtype=np.int32)
    return schedule, (np.asarray(masks, dtype=np.int64), degrees, boundaries, targets, width)


def execute(masks, degrees, boundaries, targets, width, capacity, installed, supply, links, surviving, intact):
    result = protected(masks, degrees, boundaries, targets, width, capacity, installed, supply, links, surviving, intact, -1)
    assert result[0] > 0
    return result[0]


@njit(cache=True)
def protected(masks, degrees, boundaries, targets, width, capacity, installed, supply, links, surviving, intact, allowance):
    count = len(masks)
    remaining = degrees.copy()
    active = np.empty(width, dtype=np.int32)
    finished = np.empty(width, dtype=np.int32)
    size = 0
    for index in range(count):
        if remaining[index] == 0:
            active[size] = index
            size += 1
    tick = stock = held = completed = uses = 0
    reference = balance = peak = contested = deferred = 0
    while completed < count:
        assert 0 < size <= width
        if tick >= len(supply):
            return -1, peak, contested, deferred, balance
        old = surviving[tick, stock - 1] if stock else 0
        fresh = supply[tick]
        old_pairs = held & intact[tick]
        ready = old_pairs | links[tick]
        free = ready
        requests = ended = pending = 0
        remote = 0
        for offset in range(size):
            need = masks[active[offset]]
            if need < 0:
                requests |= -need
            else:
                remote |= need
        if remote & requests & ready:
            contested += 1
        simulated = surviving[tick, reference-1] if reference else 0
        baseline = min(weight(requests & links[tick]), simulated+fresh)
        reference = min(capacity, fresh, simulated+fresh-baseline)
        required = 0
        if allowance >= 0:
            required = max(0, baseline-allowance-balance)
        if allowance == -2:
            required = min(weight(ready & requests), old+fresh)
        margin = weight(ready & requests)-required
        assert margin >= 0 and old+fresh >= required
        for offset in range(size):
            task = active[offset]
            need = masks[task]
            feasible = need > 0 and free & need == need
            charge = weight(requests & need) if feasible else 0
            if need == 0 or (feasible and charge <= margin):
                margin -= charge
                free ^= need
                finished[ended] = task
                ended += 1
                uses += 2 if need else 0
            else:
                active[pending] = task
                pending += 1
                if feasible:
                    deferred += 1
        requests &= free
        sent = 0
        while requests and old + fresh:
            bit = requests & -requests
            requests ^= bit
            free ^= bit
            sent |= bit
            uses += 1
            if old:
                old -= 1
            else:
                fresh -= 1
        assert weight(sent) >= required
        balance += weight(sent)-baseline
        peak = max(peak, -balance)
        size = 0
        for offset in range(pending):
            task = active[offset]
            if masks[task] < 0 and (-masks[task]) & sent:
                sent ^= -masks[task]
                finished[ended] = task
                ended += 1
            else:
                active[size] = task
                size += 1
        assert sent == 0
        stock = min(capacity, fresh)
        if allowance >= 0:
            assert peak <= allowance and stock+allowance+balance >= reference
        held = links[tick] & (free | old_pairs) & installed
        completed += ended
        for offset in range(ended):
            task = finished[offset]
            assert remaining[task] == 0
            remaining[task] = -1
            for edge in range(boundaries[task], boundaries[task + 1]):
                child = targets[edge]
                remaining[child] -= 1
                if remaining[child] == 0:
                    point = size
                    assert size < width
                    while point > 0 and active[point - 1] > child:
                        active[point] = active[point - 1]
                        point -= 1
                    active[point] = child
                    size += 1
        tick += 1
    assert np.all(remaining == -1) and uses == 2 * np.sum(masks > 0) + np.sum(masks < 0)
    return tick, peak, contested, deferred, balance


def aggregate(records, full):
    generator = np.random.default_rng(51628)
    summary = []
    for model in range(3):
        for risk in (0., .05):
            cells = [row for row in records if row['model'] == model and row['risk'] == risk]
            samples = 3000 if full else 100
            repeats = len(cells[0]['times'])
            selected = {ports: generator.integers(repeats, size=(samples, repeats)) for ports in [4, 8]}
            contrasts = []
            estimates = np.zeros((samples, 4))
            for row in cells:
                times = np.array(row['times'])
                observations = np.vstack([times.mean(axis=0), times[selected[row['ports']]].mean(axis=1)])
                reduction = 100 * (1 - observations[:, 1:] / observations[:, :1])
                values = np.column_stack((reduction, reduction[:, 1] - reduction[:, 0]))
                contrasts.append(values[0])
                estimates += values[1:] / len(cells)
            mean = np.mean(contrasts, axis=0)
            interval = np.quantile(estimates, [.025, .975], axis=0).T
            wins = sum(entry[-1] > 0 for entry in contrasts)
            print('Dependency order', model, risk, 'cells', len(cells), 'mean', mean.round(4),
                  'interval', interval[-1].round(4), 'positive', wins, flush=True)
            summary.append(dict(model=model, risk=risk, cells=len(cells), mean=mean.tolist(),
                                interval=interval.tolist(), positive=int(wins)))
    return summary


def run(full):
    reference = json.loads((OUT / 'allocation_full.json').read_bytes())['records']
    results = []
    checks = 0
    for ports in [4, 8]:
        jobs = {}
        for path in sorted((ROOT / 'data/compiled_arithmetic').glob('*.cliffordt.qasm')):
            for mapping in ('block', 'cyclic'):
                schedule, graph = precedence(path, mapping, ports, False)
                if graph[-1] >= ports:
                    jobs[path.name.split('.')[0] + '_' + mapping] = (schedule, graph, precedence(path, mapping, ports, True)[1])
        designs = [(0, [0]), (ports, [0]), (0, layouts(ports, ports // 2)),
                   (ports // 2, layouts(ports, ports // 4))]
        for model in range(3):
            observations = {(risk, label): [] for risk in (0., .05) for label in jobs}
            for replicate in range(48 if full else 2):
                _, supply, links, states, pairs = trace(ports, model, replicate, 18000)
                for risk in (0., .05):
                    surviving = np.cumsum(states >= risk, axis=1, dtype=np.int32)
                    intact = (pairs >= risk).all(axis=2) @ (1 << np.arange(ports, dtype=np.int64))
                    for label, (schedule, graph, layered) in jobs.items():
                        times = []
                        for index, (capacity, placements) in enumerate(designs):
                            durations = []
                            for installed in placements:
                                inputs = (capacity, installed, supply, links, surviving, intact)
                                if replicate == 0:
                                    benchmark = dispatch(schedule, ports, capacity, installed.bit_count(),
                                                         supply, links, surviving, intact, installed)[0]
                                    assert execute(*layered, *inputs) == benchmark
                                    checks += 1
                                durations.append(execute(*graph, *inputs))
                            times.append(sum(durations) / len(durations))
                        observations[risk, label].append(times)
            for (risk, label), times in observations.items():
                results.append(dict(ports=ports, name=label, risk=risk, model=model, times=times))
    assert len(results) == len([row for row in reference if row['group'] == 'arithmetic']) == 84
    print('Layered cross-checks', checks, flush=True)
    return dict(verified=True, checks=checks, policies=['immediate','states','fixed_pairs','fixed_split'],
                records=results, aggregate=aggregate(results, full))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'dependency_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT / f'dependency_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
