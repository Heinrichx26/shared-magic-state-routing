"""Chehimi et al., Algorithm 1 on feasible fixed-cardinality network configurations."""

import numpy as np


def optimize(score, initial, random, budget):
    scores = score(initial)
    current = initial[scores.argmin()].copy()
    best = current.copy()
    energy = best_energy = float(scores.min())
    scale = max(1e-10, energy*.06)
    level = max(1, (budget-len(initial))//16)
    for index in range(budget-len(initial)):
        proposal = current.copy()
        start = random.integers(2)*len(current)//2
        part = current[start:start+len(current)//2]
        first = start+random.choice(np.flatnonzero(part))
        second = start+random.choice(np.flatnonzero(1-part))
        proposal[first], proposal[second] = 0, 1
        trial = float(score(proposal[None,:])[0])
        temperature = scale * .72**(index//level)
        if trial < energy or random.random() < np.exp((energy-trial)/temperature):
            current, energy = proposal, trial
        if energy < best_energy:
            best, best_energy = current.copy(), energy
    return best
