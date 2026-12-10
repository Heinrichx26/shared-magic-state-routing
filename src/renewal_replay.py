"""Coupled potential outcomes indexed by physical site and attempt start step."""

import numpy as np
from numba import njit


@njit(cache=True)
def ready_times(bits, period):
    horizon, sites = bits.shape
    ready = np.full((horizon+period, sites), -1, np.int32)
    for start in range(horizon-1, -1, -1):
        for site in range(sites):
            ready[start, site] = start+period if bits[start, site] else ready[start+period, site]
    return ready


@njit(cache=True)
def replay(gaps, rules, ready, first, second):
    stamps = np.empty((len(rules), 4), np.int64)
    sites = (first, second)
    restart = np.zeros(2, np.int64)
    position = finish = wait = batches = 0
    while position < len(rules):
        release = finish+gaps[position]
        if max(restart) >= len(ready):
            raise ValueError('attempt-start horizon exhausted')
        left, right = ready[restart[0], first], ready[restart[1], second]
        if min(left, right) < 0:
            raise ValueError('attempt-start horizon exhausted')
        start = max(release, min(left, right))
        mask = int(left <= start)+2*int(right <= start)
        action = rules[position, mask-1]
        if action < 0:
            start = max(left, right)
            action = rules[position, 2]
        if action < 0:
            raise ValueError('unreachable injection')
        amount = 1+int(action >= 2)
        if amount == 2 and (position+1 >= len(rules) or gaps[position+1] != 0):
            raise ValueError('invalid parallel injection')
        for offset in range(amount):
            lane = (action+offset)%2
            stored = left if lane==0 else right
            assert stored <= start
            stamps[position+offset, 0] = start
            stamps[position+offset, 1] = sites[lane]
            stamps[position+offset, 2] = stored
            stamps[position+offset, 3] = action
            restart[lane] = start
        wait += start-release
        finish = start+2
        batches += 1
        position += amount
    return finish+gaps[-1], wait, batches, stamps
