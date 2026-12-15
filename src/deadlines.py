"""Independent enumeration and marginal allocation for a two-slot star."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom


OUT = Path(__file__).resolve().parents[1] / 'results'


def curve(ports, prob, survival):
    level = np.arange(ports)
    demand = binom.sf(level, ports, prob)
    marginal = survival * (binom.pmf(level[None, :], level[:, None], survival) @ demand)
    injection = np.r_[0., np.cumsum(marginal)][::-2]
    baseline = ports / 2 * (1 - (1 - prob ** 2) ** 2)
    gates = baseline + np.arange(ports // 2 + 1) * (prob * (1 - prob) * survival) ** 2
    assert np.max(np.diff(injection, 2), initial=0.) < 1e-11
    return injection, gates


def masks(width, prob):
    return [(mask, prob ** mask.bit_count() * (1 - prob) ** (width - mask.bit_count()))
            for mask in range(1 << width)]


def direct(ports, prob, survival, installed):
    memory = ports - 2 * installed.bit_count()
    supply = masks(ports, prob)
    injections = sum(min(states.bit_count(), ready.bit_count()) * chance * mass
                     for states, chance in masks(memory, survival) for ready, mass in supply)
    gates = 0.
    intact = masks(ports, survival ** 2)
    requests = [3 << position for position in range(0, ports, 2)]
    for first, weight in supply:
        remaining = [need for need in requests if first & need != need]
        gates += weight * (len(requests) - len(remaining))
        for second, mass in supply:
            for good, chance in intact:
                possible = second | (first & installed & good)
                gates += weight * mass * chance * sum(possible & need == need for need in remaining)
    return injections, gates


def run(full):
    checks = 0
    for ports, prob, survival in product([2, 4] if full else [2], [.2, .5, .8], [0., .7, .95, 1.]):
        injections, gates = curve(ports, prob, survival)
        for installed in range(1 << ports):
            stored = installed.bit_count()
            if 2 * stored <= ports:
                actual = direct(ports, prob, survival, installed)
                assert np.max(abs(np.array(actual) - [injections[stored], gates[stored]])) < 1e-10
                checks += 1
    designs = []
    for ports, prob, survival in product(([4, 8, 16, 32, 64, 128] if full else [8]), [.2, .5, .8], [.95, 1.]):
        injections, gates = curve(ports, prob, survival)
        selected = []
        for fraction in np.linspace(0., 1., 101):
            score = fraction * injections + (1 - fraction) * gates
            chosen = int(np.sum(np.diff(score) > 1e-11))
            assert max(score) - score[chosen] < 1e-9
            selected.append(chosen)
        assert np.max(np.diff(selected)) <= 0
        if ports == 8 and prob == .5 and survival == 1.:
            print('Eight spokes: injections, remote, best k:', injections, gates,
                  [selected[number] for number in (0, 5, 10, 25, 50, 100)], flush=True)
        designs.append(dict(ports=ports, prob=prob, survival=survival, injections=injections.tolist(),
                            gates=gates.tolist(), optimal_positions=selected))
    print('Independent enumerations', checks, 'allocation checks', 101 * len(designs), flush=True)
    return dict(verified=True, enumerations=checks, designs=designs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'deadlines_smoke.json').read_bytes())['verified']
    payload = run(mode == 'full')
    (OUT / f'deadlines_{mode}.json').write_text(json.dumps(payload, indent=1), encoding='utf-8')
