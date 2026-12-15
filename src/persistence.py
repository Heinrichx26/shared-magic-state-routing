"""Check repeated supply blocks and evaluate geometrically persistent switches."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from erasure import thinning, measure
from network import reverse_law, transport
from scaling import counts


OUT = Path(__file__).resolve().parents[1] / 'results'


def validate_blocks(width, slots, hazard, lengths, margins):
    size = width + 1
    survival = thinning(slots, hazard)
    prior = np.zeros(slots + 1)
    stored, fresh, links = np.indices((slots + 1, size, size))
    best_grants = np.minimum(stored + fresh, links)
    carry = np.minimum(slots, np.clip(stored + fresh - links, 0, fresh))
    checks = 0
    for duration, (first, second) in reversed(list(zip(lengths, margins))):
        future = np.broadcast_to(prior[:, None, None], stored.shape).copy()
        for unused in range(duration):
            keep = (survival @ future.reshape(slots + 1, -1)).reshape(stored.shape)
            greedy = best_grants + keep[carry, fresh, links]
            candidate = np.full_like(greedy, -np.inf)
            for previous in range(slots + 1):
                for current in range(size):
                    possible = (stored >= previous) & (fresh >= current) & (links >= previous + current)
                    for saved in range(slots + 1):
                        valid = possible & (fresh - current >= saved)
                        candidate = np.maximum(candidate, np.where(valid, previous + current + keep[saved], -np.inf))
            assert np.max(abs(candidate - greedy)) < 1e-9
            increments = np.diff(candidate, axis=0)
            for array in (increments, 1 - increments, -np.diff(increments, axis=0),
                          -np.diff(increments, axis=1), np.diff(increments, axis=2),
                          np.diff(np.diff(candidate, axis=1), axis=2)):
                assert np.min(array, initial=0) > -1e-9
            future = candidate
        coupling = reverse_law(first, second)
        prior = np.array([transport(cost, first, second, strict=True)[0] for cost in future])
        assert np.max(abs(prior - (future * coupling).sum(axis=(1, 2)))) < 1e-8
        checks += slots + 1
    return checks


def forward(width, slots, hazard, repeat):
    weights = counts(width, .5)
    survival = thinning(slots, hazard)
    dimensions = (slots + 1, width + 1)
    size = int(np.prod(dimensions))
    matrix = np.zeros((size, size))
    loss = np.zeros(size)
    for index in range(size):
        stock, supply = np.unravel_index(index, dimensions)
        residual = stock + 2 * supply - width
        saved = min(slots, supply, max(0, residual))
        loss[index] = max(0, -residual)
        law = (1 - repeat) * weights
        law[supply] += repeat
        matrix[index] = np.kron(survival[saved], law)
    equations = matrix.T - np.eye(size)
    equations[-1, :] = 1
    rhs = np.zeros(size)
    rhs[-1] = 1
    steady = np.linalg.solve(equations, rhs)
    assert steady.min() >= -1e-9 and np.max(abs(steady @ matrix - steady)) < 1e-10
    return float(steady @ loss)


def persistent(width, slots, coefficient, repeat):
    hazard = coefficient / width
    weights = counts(width, .5)
    profile = np.arange(width + 1)
    balance = np.arange(slots + 1)[:, None] + 2 * profile - width
    remaining = np.minimum(slots, np.clip(balance, 0, profile))
    address = remaining * len(weights) + profile
    deficit = np.maximum(-balance, 0)
    survival = csr_matrix(thinning(slots, hazard))
    value = np.zeros_like(balance, dtype=float)
    for iteration in range(25000):
        continuation = repeat * value + (1 - repeat) * (value @ weights)[:, None]
        future = survival @ continuation if coefficient else continuation
        updated = deficit + future.ravel()[address]
        delta = updated - value
        low, high = float(delta.min()), float(delta.max())
        if high - low < 1e-8:
            break
        value = updated - updated[0, width // 2]
    else:
        raise ArithmeticError('Persistent supply recursion failed to converge')
    loss = .5 * (low + high)
    if width <= 16:
        assert abs(loss - forward(width, slots, hazard, repeat)) < 1e-8
    if repeat == 0:
        assert abs(loss - measure(width, slots, .5, hazard)['loss']) < 1e-8
    assert loss <= float(weights @ deficit[0]) + 1e-8
    variance = (1 + repeat) / (1 - repeat)
    integral = quad(lambda fraction: np.exp(-coefficient * fraction ** 2 / variance),
                    0., min(.5, slots / width))[0]
    return dict(width=width, slots=slots, erasure=hazard, coefficient=coefficient, repeat=repeat,
                lower=low, upper=high, loss=loss, iterations=iteration + 1, limit=variance / (2 * integral),
                immediate=float(weights @ deficit[0]))


def run(full):
    generator = np.random.default_rng(514777)
    checks = 0
    for width in (range(1, 8) if full else (2, 3)):
        for slots in range(width + 1):
            for hazard in ((0, .05, .4, .9, 1.) if full else (0., .4)):
                for durations in (((2, 3, 4), (6, 1, 2), (3, 7, 1, 4)) if full else ((3, 2),)):
                    dimensions = (len(durations), 2)
                    margins = generator.dirichlet(np.full(width + 1, 1.2), size=dimensions)
                    checks += validate_blocks(width, slots, hazard, durations, margins)
    print('Block transport comparisons', checks, flush=True)
    records = []
    for width in ((8, 16, 32, 64, 128, 256, 512) if full else (8, 16)):
        for coefficient in ((0., 1.) if width <= 256 else (0.,)):
            rows = [persistent(width, width // 2, coefficient, repeat)
                    for repeat in ((0., .25, .5, .75, .9) if full else (0., .5, .75))]
            print(width, coefficient, 'loss', [round(row['loss'], 5) for row in rows],
                  'limit', [round(row['limit'], 5) for row in rows], flush=True)
            records.extend(rows)
    return dict(verified=True, checks=checks, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'persistence_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        payload = run(mode == 'full')
    (OUT / f'persistence_{mode}.json').write_text(json.dumps(payload, indent=1), encoding='utf-8')
