"""Evaluate heralded one-slot storage loss and check the Bellman saddle point."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from network import reverse_law, transport
from scaling import counts, countermonotone


OUTPUT = Path(__file__).resolve().parents[1] / 'results'


def thinning(slots, failure):
    states = np.arange(slots + 1)
    transition = binom.pmf(states[None, :], states[:, None], 1 - failure)
    assert np.max(abs(transition.sum(axis=1) - 1)) < 1e-10
    return transition


def check_game(width, slots, failure, horizon):
    factory = np.arange(width + 1)[:, None]
    ready = np.arange(width + 1)[None, :]
    first, second = counts(width, .35), counts(width, .65)
    joint = reverse_law(first, second)
    values = np.zeros(slots + 1)
    survival = thinning(slots, failure)
    for _ in range(horizon):
        future = survival @ values
        updated = []
        for old in range(slots + 1):
            grants = np.minimum(old + factory, ready)
            remaining = np.minimum(np.minimum(factory, slots), old + factory - grants)
            greedy = grants + future[remaining]
            best = np.zeros_like(greedy)
            for available in range(old + 1):
                for fresh in range(width + 1):
                    legal = (fresh <= factory) & (fresh + available <= ready)
                    keep = np.clip(factory - fresh, 0, slots)
                    best = np.maximum(best, np.where(legal, fresh + available + future[keep], 0))
            assert abs(greedy - best).max() < 1e-10
            expected, _ = transport(best, first, second)
            assert abs((joint * greedy).sum() - expected) < 1e-8
            updated.append(expected)
        values = np.array(updated)
    return (slots + 1) * horizon


def measure(width, slots, prob, failure):
    marginal = counts(width, prob)
    factory, links, mass = countermonotone(marginal, marginal)
    transition = np.zeros((slots + 1, slots + 1))
    deficit = np.zeros(slots + 1)
    waste = np.zeros(slots + 1)
    for old in range(slots + 1):
        raw = old + factory - links
        carry = np.minimum(slots, np.clip(raw, 0, factory))
        transition[old] = np.bincount(carry, mass, minlength=slots + 1)
        deficit[old] = mass @ np.maximum(0, -raw)
        waste[old] = mass @ (np.maximum(0, raw) - carry)
    effective = transition @ thinning(slots, failure)
    rows = effective.T - np.eye(slots + 1)
    rows[-1] = 1
    rhs = np.zeros(slots + 1)
    rhs[-1] = 1
    steady = np.linalg.solve(rows, rhs)
    assert min(steady) > -1e-9 and np.max(abs(steady @ effective - steady)) < 1e-10
    inserted = steady @ transition @ np.arange(slots + 1)
    loss = steady @ deficit
    assert abs(loss - steady @ waste - failure * inserted) < 1e-9
    return dict(width=width, slots=slots, prob=prob, failure=failure, loss=loss,
                discarded=steady @ waste, erased=failure * inserted, inserted=inserted)


def main(full):
    controls = sum(check_game(width, slots, failure, 6 if full else 2)
                   for width in (range(1, 7) if full else [2]) for slots in range(width + 1)
                   for failure in ([.01, .2, .8, 1.] if full else [.2]))
    print('Thinned game checks', controls, flush=True)
    result = []
    scale = json.loads((OUTPUT / 'scaling_full.json').read_bytes())['records']
    for width in ([8, 16, 32, 64, 128, 256, 512, 1024] if full else [8, 32]):
        for prob in ([.25, .5, .75] if full else [.5]):
            for slots in sorted({int(np.ceil(np.sqrt(width))), width // 4, width}):
                grid = sorted({0, 1/width, 1/np.sqrt(width), .01, .1, .25, 1.})
                rows = [measure(width, slots, prob, hazard) for hazard in grid]
                anchors = {entry['slots']:entry['loss'] for entry in scale
                           if entry['width'] == width and entry['probability'] == prob}
                assert abs(rows[-1]['loss'] - anchors[0]) < 1e-8
                if slots in anchors:
                    assert abs(rows[0]['loss'] - anchors[slots]) < 1e-8
                assert np.min(np.diff([row['loss'] for row in rows])) >= -1e-9
                if slots == width and prob == .5:
                    print(width, [(round(row['failure'], 5), round(row['loss'], 5)) for row in rows], flush=True)
                result.extend(rows)
    return dict(verified=True, checks=controls, records=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUTPUT / 'erasure_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        output = main(mode == 'full')
    (OUTPUT / f'erasure_{mode}.json').write_text(json.dumps(output, indent=1), encoding='utf-8')
