"""Finite-buffer minimax service by count transitions and transport validation."""

import argparse
from itertools import product
import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from network import reverse_law, transport


LOCATION = Path(__file__).resolve().parents[1] / 'results'


def counts(width, probability):
    probability_mass = binom.pmf(np.arange(width + 1), width, probability)
    return probability_mass / probability_mass.sum()


def countermonotone(first, second):
    locations = np.unique(np.r_[0., np.minimum(first.cumsum(), 1.), np.maximum(1 - second.cumsum(), 0.), 1.])
    intervals = np.diff(locations)
    keep = intervals > 1e-16
    sample = ((locations[1:] + locations[:-1]) / 2)[keep]
    factory = np.searchsorted(first.cumsum(), sample).clip(0, len(first) - 1)
    links = np.searchsorted(second.cumsum(), 1 - sample).clip(0, len(second) - 1)
    mass = intervals[keep] / intervals[keep].sum()
    assert abs(np.bincount(factory, mass, minlength=len(first)) - first).max() < 1e-12
    assert abs(np.bincount(links, mass, minlength=len(second)) - second).max() < 1e-12
    return factory, links, mass


def dynamic_checks(width, slots, first, second, horizon):
    values = np.zeros(slots + 1)
    factory = np.arange(width + 1)[:, None]
    links = np.arange(width + 1)[None, :]
    coupling = reverse_law(first, second)
    checks = 0
    for _ in range(horizon):
        updated = []
        for stored in range(slots + 1):
            grants = np.minimum(stored + factory, links)
            residual = np.minimum(slots, np.minimum(factory, stored + factory - grants))
            costs = grants + values[residual]
            assert np.diff(np.diff(costs, axis=0), axis=1).min() > -1e-10
            optimized = np.full_like(costs, -1.)
            for old, fresh in product(range(stored + 1), range(width + 1)):
                feasible = (fresh <= factory) & (old + fresh <= links)
                remaining = np.minimum(slots, np.maximum(0, factory - fresh))
                optimized = np.maximum(optimized, np.where(feasible, old + fresh + values[remaining], -1))
            assert np.allclose(optimized, costs, rtol=0, atol=1e-9)
            exact, _ = transport(optimized, first, second)
            assert abs(exact - (costs * coupling).sum()) < 1e-8
            checks += 1
            updated.append(exact)
        values = np.array(updated)
        if slots:
            increments = np.diff(values)
            assert increments.min() >= -1e-8 and increments.max() <= 1 + 1e-8
            if slots > 1:
                assert np.diff(increments).max() < 1e-8
    return checks


def steady(width, slots, prob):
    first = counts(width, prob)
    factory, links, mass = countermonotone(first, first)
    variance = mass @ ((factory - links) ** 2)
    capacity = np.arange(slots + 1)
    transition = np.zeros((len(capacity), len(capacity)))
    losses = np.empty(len(capacity))
    for available in capacity:
        next_state = np.minimum(slots, np.clip(available + factory - links, 0, factory))
        transition[available] = np.bincount(next_state, mass, minlength=len(capacity))
        losses[available] = mass @ np.maximum(0, links - available - factory)
    equations = transition.T - np.eye(len(capacity))
    equations[-1] = 1
    target = np.zeros(len(capacity))
    target[-1] = 1
    stationary = np.linalg.solve(equations, target)
    assert stationary.min() > -1e-9 and np.max(abs(stationary @ transition - stationary)) < 1e-10
    loss = stationary @ losses
    upper_cap = np.minimum(factory, slots)
    square = 0
    waste = 0
    for stored, weight in enumerate(stationary):
        imbalance = stored + factory - links
        shortage = np.maximum(-imbalance, 0)
        expired = np.maximum(imbalance - upper_cap, 0)
        waste += weight * (mass @ expired)
        square += weight * (mass @ (shortage ** 2 + expired ** 2 + 2 * upper_cap * expired))
    assert abs(waste - loss) < 1e-8 and abs(square - variance) < 1e-6
    return dict(width=width, slots=slots, probability=prob, loss=loss, service=width * prob - loss,
                variance=variance, predicted=variance / (2 * min(slots, width * prob)) if slots else None,
                mean_occupancy=float(stationary @ capacity))


def experiment(full):
    generator = np.random.default_rng(154862)
    validations = []
    for width in (range(1, 8) if full else [1, 3]):
        for shape in (['balanced', 'general', 'different'] if full else ['general']):
            first, second = generator.dirichlet(np.full(width + 1, .8), 2)
            if shape == 'balanced':
                first = second = counts(width, .5)
            if shape == 'different':
                first, second = counts(width, .3), counts(width, .8)
            for slots in range(width + 1):
                checked = dynamic_checks(width, slots, first, second, 8 if full else 3)
                validations.append([width, shape, slots, checked])
    print('Independent control and transport checks', sum(entry[-1] for entry in validations), flush=True)
    measures = []
    for width in ([2 ** power for power in range(1, 12)] if full else [8, 32]):
        for prob in ([.25, .5, .75] if full else [.5]):
            limits = [0, ceil(sqrt(width)), ceil(width ** .75), ceil(width * prob / 2), ceil(width * prob), width]
            rows = [steady(width, slots, prob) for slots in sorted(set(limits))]
            assert all(left['loss'] >= right['loss'] - 1e-8 for left, right in zip(rows, rows[1:]))
            if prob == .5:
                print(width, [(row['slots'], round(float(row['loss']), 5)) for row in rows], flush=True)
            measures.extend(rows)
    return dict(verified=True, checks=validations, records=measures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=['smoke', 'full'])
    scale = parser.parse_args().scale
    if scale == 'full':
        assert json.loads((LOCATION / 'scaling_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        outcome = experiment(scale == 'full')
    (LOCATION / f'scaling_{scale}.json').write_text(json.dumps(outcome, indent=1), encoding='utf-8')
