"""Compare switch connectivity using the same virtual inventory and requests."""

import argparse
import json
from math import ceil, log2
from pathlib import Path

import networkx as nx
import numpy as np
from ortools.graph.python import max_flow
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


OUTPUT = Path(__file__).resolve().parents[1] / 'results'


def fabrics(width, generator):
    order = generator.random((width, width)).argsort(axis=1)
    indices = np.arange(width)[:, None]
    result = {}
    for degree in sorted({4, ceil(log2(width)), 2 * ceil(log2(width)), 4 * ceil(log2(width))}):
        wiring = np.zeros((width, width), dtype=bool)
        wiring[indices, order[:, :degree]] = True
        result[f'random_{degree}'] = wiring
    degree = 2 * ceil(log2(width))
    result[f'cyclic_{degree}'] = (np.arange(width)[None, :] - indices) % width < degree
    return result


def cardinality(edges, check):
    if not edges.size:
        return 0
    matched = maximum_bipartite_matching(csr_matrix(edges), perm_type='column')
    good = np.where(matched >= 0)[0]
    assert np.all(edges[good, matched[good]]) and np.unique(matched[good]).size == good.size
    if check:
        reference = nx.Graph()
        left, right = np.nonzero(edges)
        reference.add_edges_from(zip(left.tolist(), (right + len(edges)).tolist()))
        assert len(nx.max_weight_matching(reference, maxcardinality=True)) == len(good)
    return int(len(good))


def hindsight(edges, inputs, requests, verify):
    slots, width = requests.shape
    allowed = np.nonzero(edges)
    periods = np.arange(slots)[:, None]
    rows, columns = [], []
    for offset in (0, 1):
        active = requests[:, allowed[0]] & inputs[offset:offset + slots, allowed[1]]
        rows.append((periods * width + allowed[0])[active])
        columns.append(((periods + offset) * width + allowed[1])[active])
    left, right = np.concatenate(rows), np.concatenate(columns)
    source = requests.size + inputs.size
    sink = source + 1
    starts = np.r_[left, np.full(int(requests.sum()), source), np.flatnonzero(inputs) + requests.size]
    ends = np.r_[right + requests.size, np.flatnonzero(requests), np.full(int(inputs.sum()), sink)]
    solver = max_flow.SimpleMaxFlow()
    arcs = solver.add_arcs_with_capacity(starts, ends, np.ones(len(starts), dtype=np.int64))
    assert solver.solve(source, sink) == solver.OPTIMAL
    reachable = np.zeros(sink + 1, dtype=bool)
    reachable[solver.get_source_side_min_cut()] = True
    assert reachable[source] and not reachable[sink]
    assert int((reachable[starts] & ~reachable[ends]).sum()) == solver.optimal_flow()
    chosen = solver.flows(arcs[:len(left)]) > 0
    allocated = left[chosen]
    assert len(allocated) == solver.optimal_flow() == len(np.unique(allocated)) == len(np.unique(right[chosen]))
    assert np.all(np.isin(right[chosen] // width - allocated // width, [0, 1]))
    if verify:
        reference = nx.Graph()
        reference.add_edges_from(zip(left.tolist(), (right + requests.size).tolist()))
        assert len(nx.algorithms.bipartite.maximum_matching(reference, top_nodes=set(left))) == 2 * len(allocated)
    return int(requests.sum() - len(allocated))


@njit(cache=True)
def live_match(neighbors, starts, inputs, requests):
    slots, width = requests.shape
    inventory = inputs[0].copy()
    visited = np.zeros(width, dtype=np.int64)
    owner = np.empty(width, dtype=np.int64)
    via = np.empty(2 * width, dtype=np.int64)
    fringe = np.empty(width + 1, dtype=np.int64)
    parent = np.empty(width, dtype=np.int64)
    kept = np.zeros((slots + 1, width), dtype=np.bool_)
    kept[0] = inventory
    expired_granted = np.zeros(slots, dtype=np.int64)
    misses = np.zeros(slots, dtype=np.int64)
    for time in range(slots):
        owner[:] = -1
        incoming = inputs[time + 1].copy()
        for position in range(2 * width):
            source = (position + time) % width
            if position < width:
                if not inventory[source]:
                    continue
                root = source
            else:
                if not incoming[source]:
                    continue
                root = width + source
            stamp = time * 2 * width + position + 1
            fringe[0] = root
            via[root] = -1
            start, stop = 0, 1
            found = False
            while start < stop and not found:
                token = fringe[start]
                start += 1
                origin = token % width
                for offset in range(starts[origin], starts[origin + 1]):
                    port = neighbors[offset]
                    if visited[port] == stamp or not requests[time, port]:
                        continue
                    visited[port] = stamp
                    previous = owner[port]
                    if previous < 0:
                        while token >= 0:
                            owner[port] = token
                            if token == root:
                                break
                            port = via[token]
                            token = parent[port]
                        found = True
                        break
                    via[previous] = port
                    parent[port] = token
                    fringe[stop] = previous
                    stop += 1
            if found:
                if root < width:
                    expired_granted[time] += 1
                else:
                    incoming[source] = False
        inventory = incoming
        kept[time + 1] = inventory
        misses[time] = requests[time].sum() - (owner >= 0).sum()
    return misses, expired_granted, kept


def oldest_first(edges, inputs, requests, check):
    adjacency = csr_matrix(edges.T)
    missed, expiring, kept = live_match(adjacency.indices, adjacency.indptr, inputs, requests)
    assert not np.any(kept & ~inputs)
    assert np.array_equal((inputs[1:] & ~kept[1:]).sum(axis=1) + expiring, requests.sum(axis=1) - missed)
    if check:
        for time in range(len(requests)):
            available = edges[requests[time]][:, kept[time]]
            assert cardinality(available, True) == expiring[time]
            both = np.column_stack([available, edges[requests[time]][:, inputs[time + 1]]])
            assert cardinality(both, True) == int(requests[time].sum()) - missed[time]
    return int(missed.sum())


def replay(width, seed, pattern, steps, warmup, full):
    generator = np.random.default_rng([23177, width, seed])
    designs = fabrics(width, generator)
    old = np.empty(0, dtype=int)
    pooled = []
    gaps = {name: [] for name in designs}
    inputs = np.zeros((steps + 1, width), dtype=bool)
    requests = np.zeros((steps, width), dtype=bool)
    for time in range(steps + warmup):
        active = generator.random(width) < .5
        separate = generator.random(width) < .5
        ready = separate if pattern == 'independent' else ~active
        if time == warmup:
            inputs[0, old] = True
        if time >= warmup:
            inputs[time - warmup + 1] = active
            requests[time - warmup] = ready
        fresh = np.flatnonzero(active)
        ports = np.flatnonzero(ready)
        count = min(len(old) + len(fresh), len(ports))
        expiring = min(len(old), count)
        used = count - expiring
        chosen = np.r_[old[:expiring], fresh[len(fresh)-used:]]
        old = fresh[:len(fresh)-used]
        assert len(chosen) == count and len(old) + used == len(fresh)
        if time < warmup:
            continue
        pooled.append(int(len(ports)-count))
        for name, edges in designs.items():
            allowed = edges[np.ix_(ports[:count], chosen)]
            actual = cardinality(allowed, not full and time < warmup + 6)
            gaps[name].append(count - actual)
    degree = 2 * ceil(log2(width))
    oracle = {label: hindsight(designs[f'{label}_{degree}'], inputs, requests, not full)
              for label in ('random', 'cyclic')}
    oldest = {label: oldest_first(designs[f'{label}_{degree}'], inputs, requests, not full)
              for label in ('random', 'cyclic')}
    for label, missed in oracle.items():
        assert sum(pooled) <= missed <= sum(pooled) + sum(gaps[f'{label}_{degree}'])
        assert missed <= oldest[label]
    return dict(width=width, seed=seed, pattern=pattern, warmup=warmup, slots=steps, offline=oracle, oldest=oldest,
                pooled=int(sum(pooled)), deficits={name:sum(gap) for name, gap in gaps.items()},
                maxima={name:max(gap) for name,gap in gaps.items()})


def experiment(full):
    rows = []
    for width in ([32,64,128,256] if full else [32]):
        for pattern in ['independent','opposite']:
            group = [replay(width, seed, pattern, 256 if full else 16, 2 * width, full)
                     for seed in range(12 if full else 2)]
            denominator = sum(entry['slots'] for entry in group)
            print('Oldest-first extra misses', {name:round(sum(row['oldest'][name]-row['pooled'] for row in group)/denominator,5)
                                                 for name in ['random','cyclic']}, flush=True)
            print('Offline extra misses', {name:round(sum(row['offline'][name]-row['pooled'] for row in group)/denominator,5)
                                            for name in ['random','cyclic']}, flush=True)
            print(width, pattern, 'pooled', sum(entry['pooled'] for entry in group)/denominator,
                  {name:round(sum(row['deficits'][name] for row in group)/denominator, 4)
                   for name in group[0]['deficits']},flush=True)
            rows.extend(group)
    return dict(verified=True, samples=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUTPUT / 'sparse_smoke.json').read_bytes())['verified']
    outcome = experiment(mode == 'full')
    (OUTPUT / f'sparse_{mode}.json').write_text(json.dumps(outcome, indent=1), encoding='utf-8')
