"""Check the finite matching theorem and solve storage control instances."""

import argparse
import json
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np

from network import Hub, binomial, graph, independent, matches, pool_rate, reverse_law


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results'


def one_lane(epochs, lifetime, full):
    examples = list(product(range(2), repeat=epochs * 2))
    sizes = {}
    for stream in examples:
        fresh, links = stream[:epochs], stream[epochs:]
        supply = []
        completed = 0
        for now, (new, ready) in enumerate(zip(fresh, links)):
            supply = [time for time in supply if time >= now - lifetime]
            if new:
                supply.append(now)
            if ready and supply:
                supply.pop(0)
                completed += 1
        sizes[stream] = completed
        if full or sum(stream) % 2 == 0:
            reference = nx.Graph()
            reference.add_edges_from((time, epochs + now) for time in range(epochs) for now in range(epochs)
                                     if fresh[time] and links[now] and time <= now <= time + lifetime)
            assert completed == len(nx.max_weight_matching(reference, maxcardinality=True))
    for stream in examples:
        for slot in range(epochs):
            if stream[slot] or stream[slot + epochs]:
                continue
            left, right, both = [tuple(int(bit or index in active) for index, bit in enumerate(stream))
                                 for active in ({slot}, {slot + epochs}, {slot, slot + epochs})]
            assert sizes[stream] + sizes[both] >= sizes[left] + sizes[right]
    return len(examples)


def pooled(full):
    output = []
    for width in ([1, 2, 4, 8, 16, 32] if full else [1, 2]):
        for first, second in ([(.2, .2), (.5, .5), (.7, .65), (.85, .85), (.9, .45)] if full else [(.5, .5)]):
            factory, link = binomial(width, first), binomial(width, second)
            law = reverse_law(factory, link)
            assert np.allclose(law.sum(axis=0), link) and np.allclose(law.sum(axis=1), factory)
            rank = np.minimum.outer(np.arange(width + 1), np.arange(width + 1))
            now, independent_rate = (law * rank).sum(), factory @ rank @ link
            rate = pool_rate(law)
            assert rate + 1e-9 >= independent_rate >= now - 1e-9
            if width == 1:
                overlap = max(0, first + second - 1)
                predicted = first * second + overlap * (1 - first) * (1 - second) / (1 - overlap)
                assert abs(rate - predicted) < 1e-9
            output.append(dict(width=width, first=first, second=second, immediate=now,
                               independent=independent_rate, stored=rate))
    return output


def evaluate(full):
    checks = sum(one_lane(6 if full else 3, age, full) for age in (0, 1, 2, 3))
    print('Time-expanded path checks:', checks, flush=True)
    pools = pooled(full)
    print('Matched half-yield pool:', [(row['width'], round(row['immediate'], 4),
                                         round(row['stored'], 4)) for row in pools if row['first'] == .5], flush=True)
    cases = []
    for width in ([2, 3, 4] if full else [2]):
        for topology in (['line', 'ring', 'pool', 'split'] if full else ['pool', 'split']):
            for seed in range(4 if full else 1):
                rng = np.random.default_rng(3706033 + seed + 100 * width)
                probs = rng.uniform(.22, .84, size=(2, width)) if seed else np.full((2, width), .5)
                hub = Hub(graph(width, topology), *[independent(row) for row in probs])
                result = hub.solve(160)
                if topology == 'pool' and seed == 0:
                    exact = next(row['stored'] for row in pools if row['width'] == width and row['first'] == .5) if width != 3 else pool_rate(reverse_law(binomial(3,.5), binomial(3,.5)))
                    assert abs(result['lower'] - exact) < 1e-7
                assert result['upper'] - result['lower'] < 1e-7
                cases.append(dict(width=width, topology=topology, seed=seed, probs=probs.tolist(), **result))
        print('width', width, 'max gap', max(row['upper'] - row['lower'] for row in cases),
              'max sweeps', max(row['steps'] for row in cases), flush=True)
    return dict(verified=True, path_checks=checks, pools=pools, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUTPUT / 'certificate_smoke.json').read_bytes())['verified']
    payload = evaluate(mode == 'full')
    (OUTPUT / f'certificate_{mode}.json').write_text(json.dumps(payload, indent=1), encoding='utf-8')
