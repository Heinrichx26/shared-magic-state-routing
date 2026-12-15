"""Zhong et al., Algorithm 1, and Algorithm 2 for deterministic in-slot generation."""

import numpy as np


def assign(interactions, capacity, costs):
    remaining = np.asarray(capacity).copy()
    groups = np.full(len(interactions), -1, dtype=int)
    for wire in np.argsort(-interactions.sum(axis=1), kind='stable'):
        placed = np.flatnonzero(groups >= 0)
        candidates = np.flatnonzero(remaining > 0)
        if not len(candidates):
            raise ValueError('Insufficient capacity')
        incremental = costs[candidates][:, groups[placed]] @ interactions[wire, placed]
        best = candidates[np.argmin(incremental)]
        groups[wire] = best
        remaining[best] -= 1
    return groups


def just_in_time(operations, parents, groups, budgets, horizon):
    occupied = np.zeros((len(budgets), horizon), dtype=np.int32)
    assigned = []
    for wires, previous in zip(operations, parents):
        tick = 1 + max((assigned[index] for index in previous), default=-1)
        modules = sorted({groups[wire] for wire in wires})
        if len(modules) > 1:
            while tick < horizon and any(occupied[node, tick] >= budgets[node] for node in modules):
                tick += 1
            if tick < horizon:
                occupied[modules, tick] += 1
        if tick >= horizon:
            raise ValueError('Insufficient horizon')
        assigned.append(tick)
    assert (occupied <= np.asarray(budgets)[:,None]).all()
    return assigned
