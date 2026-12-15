"""Concurrent delivery under prefix constraints with independent exhaustive checks."""

import argparse
from itertools import combinations, product
import json

import networkx as nx
import numpy as np
from numba import njit

from allocation import weight
from design import reserve_curve
from replay import OUT


def endpoints(edges):
    masks = {0}
    for first, second in edges:
        edge = (1 << first) | (1 << second)
        masks |= {mask | edge for mask in masks if not mask & edge}
    return sorted(masks, key=lambda mask:(-mask.bit_count(), mask))


def matching(ports, edges, ready, eligible, required):
    graph = nx.Graph()
    graph.add_edges_from((first, second, {'weight':1}) for first, second in edges
                         if ready >> first & 1 and ready >> second & 1)
    for dummy in range(ports, ports+required):
        graph.add_weighted_edges_from((dummy, port, ports+1) for port in range(ports) if eligible >> port & 1)
    selected = nx.max_weight_matching(graph)
    assert sum(max(edge) >= ports for edge in selected) == required
    return len(selected)-required


def audit(full):
    checks = 0
    ports = 4
    choices = list(combinations(range(ports), 2))
    for graph in (range(1 << len(choices)) if full else [5, 25, 63]):
        edges = [edge for index, edge in enumerate(choices) if graph >> index & 1]
        masks = endpoints(edges)
        for status in product(range(3), repeat=ports):
            ready = sum(1 << port for port, state in enumerate(status) if state > 0)
            eligible = sum(1 << port for port, state in enumerate(status) if state == 2)
            for required in range(eligible.bit_count()+1):
                optimum = max(mask.bit_count()//2 for mask in masks if not mask & ~ready and
                              (eligible & ~mask).bit_count() >= required)
                assert matching(ports, edges, ready, eligible, required) == optimum
                checks += 1
    transitions = 0
    for capacity in range(1, (6 if full else 3)):
        for current, reference, credit in product(range(capacity+1), repeat=3):
            if reference > current+credit:
                continue
            for arrivals, fresh in product(range(capacity+2), repeat=2):
                baseline = min(arrivals+reference, fresh)
                threshold = max(0, baseline-credit)
                assert threshold <= min(arrivals+current, fresh)
                original = min(capacity, arrivals, arrivals+reference-baseline)
                for grants in range(threshold, min(arrivals+current, capacity+1)+1):
                    actual = min(capacity, arrivals, arrivals+current-grants)
                    for survival in range(1 << capacity):
                        left = (survival & ((1 << actual)-1)).bit_count()
                        right = (survival & ((1 << original)-1)).bit_count()
                        assert right <= left+credit+grants-baseline
                        transitions += 1
    print('Matching checks', checks, 'transition checks', transitions, flush=True)
    return checks, transitions


@njit(cache=True)
def dispatch(options, installed, capacity, allowed, method, supplies, links, survivors, intact):
    old = reference = held = grants = base = completed = violations = peak = 0
    for tick in range(len(links)):
        fresh = links[tick]
        new = supplies[tick]
        stored = held & intact[tick]
        available = fresh | stored
        baseline = min(weight(fresh), reference+new)
        needed = max(0, baseline+base-grants-allowed)
        if method != 0:
            assert needed <= min(weight(available), old+new)
        if method == 0:
            required = 0
        elif method == 1:
            required = min(weight(available), old+new)
        else:
            required = needed
        chosen = 0
        for mask in options:
            if not mask & ~available and weight(available & ~mask) >= required:
                chosen = mask
                break
        free = available ^ chosen
        sent = min(old+new, weight(free))
        assert sent >= required
        pending = sent
        for group in (free & stored, free & ~stored & ~installed, free & ~stored & installed):
            while pending and group:
                lowest = group & -group
                chosen |= lowest
                group ^= lowest
                pending -= 1
        assert not pending
        served = weight(chosen)-sent
        assert served % 2 == 0
        completed += served//2
        grants += sent
        base += baseline
        violations += int(base-grants > allowed)
        peak = max(peak, base-grants)
        kept = min(capacity, new, old+new-sent)
        other = min(capacity, new, reference+new-baseline)
        old = survivors[tick, kept]
        reference = survivors[tick, other]
        held = fresh & (stored | ~chosen) & installed
        if method != 0:
            assert base-grants <= allowed and reference <= old+allowed+grants-base
    return completed, grants, base, violations, peak


def trials(full):
    ports, horizon, risk = 8, 64, .05
    target = 1.
    results = []
    for repeat in [0., .5, .75]:
        curve = reserve_curve(ports, repeat, risk, horizon)
        for coupled in [False, True]:
            batch = []
            for sample in range(128 if full else 4):
                random = np.random.default_rng([701872, sample])
                edges = [edge for edge in combinations(range(ports),2) if random.random() < .3]
                options = np.array(endpoints(edges), dtype=np.int64)
                order = random.permutation(ports)
                drawn = np.maximum.accumulate(np.arange(horizon)*(random.random(horizon)>=repeat))
                links = random.integers(1 << ports, size=horizon)[drawn]
                supply = random.binomial(ports, .5, size=horizon)[drawn]
                if coupled:
                    supply = ports-np.array([int(mask).bit_count() for mask in links])
                survivors = np.column_stack([np.zeros(horizon, dtype=int), np.cumsum(random.random((horizon,ports)) >= risk,axis=1)])
                intact = (random.random((horizon,ports,2)) >= risk).all(axis=2) @ (1 << np.arange(ports,dtype=np.int64))
                for count in range(ports//2+1):
                    capacity = ports-2*count
                    if curve[capacity] > target:
                        continue
                    installed = sum(1 << int(port) for port in order[:count])
                    allowance = int(np.floor(horizon*(target-curve[capacity])))
                    tests = [(0, 0), (1, 0), (2, 0), (2, allowance)]
                    values = [dispatch(options, installed, capacity, slack, policy, supply, links, survivors, intact)
                              for policy, slack in tests]
                    assert len(set(item[2] for item in values)) == 1
                    assert all(item[3] == 0 for item in values[1:])
                    assert all(2*item[0]+item[1] <= sum(int(mask).bit_count() for mask in links) for item in values)
                    batch.append(dict(count=count, allowed=allowance, sample=sample, values=values))
            for count in sorted({item['count'] for item in batch}):
                entries = [item for item in batch if item['count'] == count]
                values = np.array([item['values'] for item in entries])
                means = values.mean(axis=0)
                print(repeat, coupled, count, entries[0]['allowed'], 'gates', means[:,0].round(2),
                      'delivery',means[:,1].round(1), 'breach', np.mean(values[:,0,3]>0),flush=True)
            results.append(dict(repeat=repeat, coupled=coupled, records=batch))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT/'admission_smoke.json').read_bytes())['verified']
    result = dict(verified=True, checks=audit(mode == 'full'), trials=trials(mode == 'full'))
    (OUT/f'admission_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf8')
