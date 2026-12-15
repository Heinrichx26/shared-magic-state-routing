"""Dou et al., LarQucut, hotness mapping on fully connected modules."""

import numpy as np


def assign(interactions, capacity, quality):
    remaining = np.asarray(capacity).copy()
    hotness = interactions.sum(axis=1)
    groups = np.full(len(interactions), -1, dtype=int)
    for wire in np.argsort(-hotness, kind='stable'):
        if groups[wire] >= 0:
            continue
        partners = [other for other in np.flatnonzero(interactions[wire]) if groups[other] < 0]
        partners.sort(key=lambda other:(-interactions[wire, other], -hotness[other], other))
        needed = 1+len(partners)
        def rank(port):
            return (remaining[port] < needed, abs(remaining[port]-needed), -quality[port], port)
        port = min(np.flatnonzero(remaining > 0), key=rank)
        bundle = [wire, *partners][:remaining[port]]
        groups[bundle] = port
        remaining[port] -= len(bundle)
    assert np.min(groups) >= 0 and np.min(remaining) >= 0
    return groups
