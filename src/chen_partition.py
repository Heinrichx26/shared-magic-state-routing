"""Chen et al., Eq. (10) restricted to capacity-feasible assignments."""

import numpy as np
from numba import njit


@njit(cache=True)
def anneal(edges, offsets, neighbours, initial, proposals, draws, temperatures):
    current = initial.copy()
    best = current.copy()
    cost = best_cost = 0.
    for step in range(len(draws)):
        first, second = proposals[step]
        left, right = current[first], current[second]
        if left == right:
            continue
        delta = 0.
        for wire, origin, destination, partner in ((first,left,right,second),(second,right,left,first)):
            for point in range(offsets[wire],offsets[wire+1]):
                other = neighbours[point]
                if other != partner:
                    delta += edges[point]*(int(current[other] != destination)-int(current[other] != origin))
        if delta <= 0 or draws[step] < np.exp(-delta/temperatures[step]):
            current[first], current[second] = right, left
            cost += delta
            if cost < best_cost:
                best_cost = cost
                best = current.copy()
    return best, best_cost


def assign(interactions, ports, seed, phi=.25, starts=8):
    width = len(interactions)
    random = np.random.default_rng(seed)
    first, second = np.nonzero(interactions)
    edges = (1-phi)*interactions[first,second]-phi
    offsets = np.cumsum(np.r_[0, np.bincount(first, minlength=width)])
    initial = np.arange(width) % ports
    length = max(4000, 350*width)
    schedule = np.geomspace(max(1.,np.mean(edges)*2), .015, length)
    optimum = np.inf
    for trial in range(starts):
        if trial == 1:
            initial = np.arange(width)*ports//width
        elif trial > 1:
            initial = random.permutation(initial)
        state, change = anneal(edges, offsets, second, initial, random.integers(width, size=(length,2)),
                               random.random(length), schedule)
        value = edges[state[first] != state[second]].sum()/2
        assert abs(value-edges[initial[first] != initial[second]].sum()/2-change) < 1e-6
        if value < optimum:
            optimum, groups = value, state
    assert np.ptp(np.bincount(groups, minlength=ports)) <= 1
    return groups
