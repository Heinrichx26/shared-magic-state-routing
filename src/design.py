"""Finite service guarantees and fixed endpoint placement for a quantum star."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb
import argparse
import json

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from replay import OUT


@lru_cache(None)
def reserve_curve(ports, repeat, risk, horizon=64, rates=None):
    counts = np.arange(ports + 1)
    weights = np.array([comb(ports, count) / 2**ports for count in counts])
    if rates is not None:
        weights = np.array([1.])
        for rate in rates:
            weights = np.convolve(weights, [1-rate, rate])
        assert len(weights) == ports + 1 and np.allclose(weights, weights[::-1], atol=1e-12, rtol=0)
    survival = np.zeros((ports + 1, ports + 1))
    for kept in range(ports + 1):
        for left in range(kept + 1):
            survival[kept, left] = comb(kept, left) * (1-risk)**left * risk**(kept-left)
    loss = []
    for capacity in range(ports + 1):
        stock = np.arange(capacity + 1)[:, None]
        grants = np.minimum(stock + counts, ports - counts)
        saved = np.minimum(capacity, counts - np.maximum(grants-stock, 0))
        future = np.zeros_like(grants, dtype=float)
        for step in range(horizon):
            mixed = repeat * future + (1-repeat) * (future @ weights)[:, None]
            after = survival[:capacity+1, :capacity+1] @ mixed
            future = grants + after[saved, counts]
        loss.append(ports / 2 - float(future[0] @ weights) / horizon)
    assert min(loss) >= -1e-10 and max(np.diff(loss)) < 1e-10
    assert min(np.diff(loss, n=2)) > -1e-10
    return tuple(loss)


def budget(loss, target):
    ports = len(loss) - 1
    return max((count for count in range(ports // 2 + 1) if loss[ports-2*count] <= target + 1e-10), default=-1)


@lru_cache(None)
def wait(first, second, repeat, risk, equipment):
    probabilities = np.array([(1-first)*(1-second), first*(1-second), (1-first)*second])
    transitions = repeat * np.eye(3) + (1-repeat) * probabilities[None, :]
    for origin, destination in [(1, 2), (2, 1)]:
        if equipment & origin:
            transitions[origin, destination] *= 1 - (1-risk)**2
    return 1 + float(probabilities @ np.linalg.solve(np.eye(3)-transitions, np.ones(3)))


def weights(traffic, rates, repeat, risk):
    single = np.zeros(len(rates))
    shared = {}
    base = 0.
    for (first, second), mass in sorted(traffic.items()):
        times = [wait(rates[first], rates[second], repeat, risk, mask) for mask in range(4)]
        base += mass * times[0]
        gain, other, both = [mass * (times[0] - duration) for duration in times[1:]]
        overlap = gain + other - both
        assert -1e-7 <= overlap <= min(gain, other) + 1e-7
        single[first] += max(0., gain-overlap)
        single[second] += max(0., other-overlap)
        shared[first, second] = max(0., overlap)
    return single, shared, base


def value(single, shared, mask):
    return sum(amount for port, amount in enumerate(single) if mask >> port & 1) + sum(
        amount for (first, second), amount in shared.items() if mask & ((1 << first) | (1 << second)))


def top(scores, count):
    return sum(1 << int(port) for port in np.argsort(-scores, kind='stable')[:count])


def adjacency(single, shared):
    neighbours = [dict() for _ in single]
    for (first, second), amount in shared.items():
        neighbours[first][second] = neighbours[second][first] = amount
    return neighbours


def greedy(single, shared, count):
    neighbours = adjacency(single, shared)
    scores = single + np.array([sum(items.values()) for items in neighbours])
    mask = 0
    for _ in range(count):
        best = int(np.argmax(scores))
        mask |= 1 << best
        scores[best] = -np.inf
        for port, amount in neighbours[best].items():
            scores[port] -= amount
    return mask


def round_placement(single, shared, count):
    ports = len(single)
    if count == 0:
        return 0, 0., 0
    rows, columns, values = [], [], []
    for index, (first, second) in enumerate(shared):
        rows.extend([index]*3)
        columns.extend([first, second, ports+index])
        values.extend([-1., -1., 1.])
    costs = np.r_[single, list(shared.values())]
    constraints = coo_matrix((values, (rows, columns)), shape=(len(shared), len(costs)))
    solution = linprog(-costs, A_ub=constraints, b_ub=np.zeros(len(shared)),
                       A_eq=np.r_[np.ones(ports), np.zeros(len(shared))][None, :], b_eq=[count],
                       bounds=(0., 1.), method='highs')
    assert solution.success
    fractions = np.clip(solution.x[:ports], 0., 1.)
    neighbours = adjacency(single, shared)
    fractional = [port for port in range(ports) if 1e-8 < fractions[port] < 1-1e-8]
    initial = len(fractional)
    while len(fractional) >= 2:
        first, second = fractional.pop(), fractional.pop()
        lower = -min(fractions[first], 1 - fractions[second])
        upper = min(1 - fractions[first], fractions[second])
        gradient = [single[port] + sum(amount*(1-fractions[other]) for other, amount in neighbours[port].items())
                    for port in (first, second)]
        curvature = neighbours[first].get(second, 0.)
        change = max((lower, upper), key=lambda step: step*(gradient[0]-gradient[1]+step*curvature))
        fractions[first] += change
        fractions[second] -= change
        fractional.extend(port for port in (first, second) if 1e-8 < fractions[port] < 1-1e-8)
    rounded = top(fractions, count)
    best = max((rounded, greedy(single, shared, count)), key=lambda mask: value(single, shared, mask))
    upper_bound = float(-solution.fun)
    assert best.bit_count() == count
    assert .75 * upper_bound - 1e-7 <= value(single, shared, rounded) <= upper_bound + 1e-7
    return best, upper_bound, initial


def enumerate_wait(first, second, repeat, risk):
    pattern = np.array([(1-first)*(1-second), first*(1-second), (1-first)*second, first*second])
    answers = np.zeros(4)
    for path in product(range(4), repeat=4):
        chance = pattern[path[0]]
        for before, current in zip(path, path[1:]):
            chance *= repeat * (before == current) + (1-repeat)*pattern[current]
        for equipment in range(4):
            outstanding = chance
            for tick, current in enumerate(path):
                answers[equipment] += outstanding
                if current == 3:
                    break
                if tick and (current | (equipment & path[tick-1])) == 3:
                    outstanding *= 1 - (1-risk)**2
    for equipment, expected in enumerate(answers):
        matrix = repeat * np.eye(3) + (1-repeat) * pattern[None, :3]
        if equipment & 1:
            matrix[1, 2] *= 1 - (1-risk)**2
        if equipment & 2:
            matrix[2, 1] *= 1 - (1-risk)**2
        truncated = 1 + pattern[:3] @ (np.eye(3)+matrix+matrix@matrix) @ np.ones(3)
        assert abs(expected-truncated) < 1e-10
    assert abs(wait(first, second, repeat, risk, 0) - (1 + (1-first*second)/((1-repeat)*first*second))) < 1e-9
    for equipment in range(4):
        original = wait(first, second, 0., risk, equipment)
        assert abs(wait(first, second, repeat, risk, equipment) - 1 - (original-1)/(1-repeat)) < 1e-8


def check_concavity(full):
    generator = np.random.default_rng(72118)
    tested = 0
    for ports in ([3, 6, 12] if full else [3]):
        stocks = np.arange(ports+1)
        for trial in range(120 if full else 5):
            future = np.zeros((ports+1, ports+1))
            for _ in range(16):
                supply, links = generator.integers(0, ports+1, size=2)
                erasure = generator.random()
                survival = np.zeros_like(future)
                for kept in stocks:
                    for left in range(kept+1):
                        survival[kept, left] = comb(kept, left)*(1-erasure)**left*erasure**(kept-left)
                grants = np.minimum(links, supply+stocks)
                saved = np.minimum(stocks[:, None], supply - np.maximum(0, grants-stocks))
                future = grants + (future @ survival.T)[stocks[:, None], saved]
                for gap in [0, 1, 2]:
                    left = stocks[:ports+1-gap]
                    residual = (future[2:, left+gap]+future[:-2, left] - future[1:-1, left+gap//2]
                                - future[1:-1, left+(gap+1)//2])
                    assert residual.max() < 1e-9
                    tested += residual.size
    return tested


def run(full):
    tested = check_concavity(full)
    curves = []
    for ports in ([4, 8, 16, 32, 64] if full else [4, 8]):
        for repeat, risk in product((0., .5, .75, .9), (0., .05)):
            loss = reserve_curve(ports, repeat, risk)
            curves.append(dict(ports=ports, repeat=repeat, risk=risk, loss=loss))
            if ports == 8 or (ports == 32 and not risk):
                print('loss', ports, repeat, risk, np.round(loss[:9], 4), 'best', round(loss[-1],4))
    for first, second, repeat, risk in product((.2, .5), (.5, .8), (0., .75), (0., .05)):
        enumerate_wait(first, second, repeat, risk)
    generator = np.random.default_rng(927751)
    records = []
    for ports in ([8, 12, 32, 64, 128, 256] if full else [8, 32]):
        for trial in range(12 if full else 2):
            rates = generator.choice([.15, .35, .65, .85], size=ports).tolist()
            jobs = Counter(tuple(sorted(generator.choice(ports, 2, replace=False).tolist())) for _ in range(ports*6))
            single, shared, base = weights(jobs, rates, (0., .75)[trial%2], .05)
            load = np.zeros(ports)
            for edge, volume in jobs.items():
                load[list(edge)] += volume
            for count in [ports//4, ports//2]:
                design, upper, fractional = round_placement(single, shared, count)
                gain = value(single, shared, design)
                optimum = None
                if ports <= 12:
                    optimum = max(value(single, shared, sum(1 << port for port in group))
                                  for group in combinations(range(ports), count))
                    assert gain <= optimum + 1e-7 and optimum <= upper + 1e-7
                records.append(dict(ports=ports, trial=trial, count=count, base=base, gain=gain,
                                    upper=upper, optimum=optimum, fractional=fractional,
                                    degree=value(single, shared, top(load, count)),
                                    greedy=value(single, shared, greedy(single, shared, count))))
    print('Designs', len(records), 'min. certificate', min(row['gain']/row['upper'] for row in records),
          'fractional', sum(row['fractional'] > 0 for row in records),
          'mean savings v traffic', np.mean([(row['gain']-row['degree'])/(row['base']-row['degree']) for row in records]))
    dense = []
    for ports in ([8, 16, 32, 64, 128] if full else [8]):
        for rate in (.15, .5, .85):
            single, shared, base = weights({edge:1 for edge in combinations(range(ports), 2)}, [rate]*ports, 0., 0.)
            design, upper, fractional = round_placement(single, shared, ports//2)
            gain = value(single, shared, design)
            assert fractional == ports and abs(gain-value(single, shared, (1 << (ports//2))-1)) < 1e-6
            dense.append(dict(ports=ports, rate=rate, gain=gain, upper=upper, fractional=fractional))
    print('Midpoints', tested, 'cliques', len(dense), 'min. certificate', min(row['gain']/row['upper'] for row in dense))
    return dict(verified=True, tested=tested, curves=curves, records=records, dense=dense)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'design_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT / f'design_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
