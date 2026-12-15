"""Service when factory and link means differ by a fixed number of grants."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from threadpoolctl import threadpool_limits

from erasure import thinning
from scaling import counts, countermonotone


OUT = Path(__file__).resolve().parents[1] / 'results'


def limit(prob, capacity, shift, hazard):
    variance = 4 * prob * (1 - prob)
    integrand = lambda point: np.exp((2 * shift * point - hazard * point ** 2) / variance)
    area, error = quad(integrand, 0, min(capacity, prob))
    assert error < 1e-8
    return variance / (2 * area)


def fixed(width, shift, hazard, capacity):
    slots = int(width * capacity)
    factory, links, mass = countermonotone(counts(width, .5 + shift / width), counts(width, .5))
    probabilities = np.zeros((slots + 1, slots + 1))
    shortage = np.zeros(slots + 1)
    waste = np.zeros(slots + 1)
    for previous in range(slots + 1):
        balance = previous + factory - links
        saved = np.minimum(slots, np.clip(balance, 0, factory))
        probabilities[previous] = np.bincount(saved, mass, minlength=slots+1)
        shortage[previous] = mass @ np.maximum(0, -balance)
        waste[previous] = mass @ (np.maximum(0, balance) - saved)
    transition = probabilities @ thinning(slots, hazard / width)
    equations = transition.T - np.eye(slots + 1)
    equations[-1] = 1
    rhs = np.zeros(slots + 1)
    rhs[-1] = 1
    stationary = np.linalg.solve(equations, rhs)
    assert stationary.min() >= -1e-9 and np.max(abs(stationary @ transition - stationary)) < 1e-9
    saved_mean = stationary @ probabilities @ np.arange(slots + 1)
    loss = stationary @ shortage
    assert abs(loss + shift - stationary @ waste - saved_mean * hazard / width) < 1e-8
    return dict(width=width, shift=shift, hazard=hazard, capacity=capacity, loss=loss,
                limit=limit(.5, capacity, shift, hazard))


def run(full):
    matched = json.loads((OUT / 'erasure_full.json').read_bytes())['records']
    data = []
    for width in ([16, 32, 64, 128, 256, 512, 1024] if full else [16]):
        for capacity in ([.25, .5, 1.] if full else [1.]):
            for hazard in ([0, 1, 4] if full else [1]):
                grid = [fixed(width, shift, hazard, capacity) for shift in ([-2, -1, 0, 1, 2] if full else [-1,0,1])]
                assert np.max(np.diff([entry['loss'] for entry in grid])) < 0
                if capacity in (.25, 1) and hazard in (0, 1):
                    anchor = next(row for row in matched if row['prob']==.5 and row['slots']==int(width * capacity)
                                  and row['width']==width and row['failure']==hazard / width)
                    assert abs(anchor['loss'] - grid[len(grid)//2]['loss']) < 1e-8
                if capacity == 1 and hazard == 1:
                    print(width, [(entry['shift'], round(float(entry['loss']), 4), round(entry['limit'], 4)) for entry in grid])
                data.extend(grid)
    return dict(verified=True, records=data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=['smoke', 'full'])
    mode = parser.parse_args().scale
    if mode == 'full':
        assert json.loads((OUT / 'imbalance_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        records = run(mode == 'full')
    (OUT / f'imbalance_{mode}.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
