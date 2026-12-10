"""Integer transportation oracle for two nonsynchronized factory banks."""

import numpy as np
from numba import njit


@njit(cache=True)
def transport(cost, supply, demand):
    rows, columns = cost.shape
    if len(supply) != rows or len(demand) != columns or supply.sum() != demand.sum():
        raise ValueError('Incompatible transport marginals')
    if np.any(supply < 0) or np.any(demand < 0):
        raise ValueError('Negative marginal')
    count = rows + columns
    allocation = np.zeros_like(cost)
    free = supply.copy()
    need = demand.copy()
    infinity = np.int64(1 << 48)
    while free.sum():
        root = int(np.flatnonzero(free)[0])
        distances = np.full(count, infinity, dtype=np.int64)
        distances[root] = 0
        previous = np.full(count, -1, dtype=np.int64)
        for iteration in range(count):
            changed = False
            for left in range(rows):
                for right in range(columns):
                    vertex = rows + right
                    edge = cost[left, right]
                    if distances[left] != infinity and distances[vertex] > distances[left] + edge:
                        distances[vertex] = distances[left] + edge
                        previous[vertex] = left
                        changed = True
                    if allocation[left, right] and distances[vertex] != infinity and distances[left] > distances[vertex] - edge:
                        distances[left] = distances[vertex] - edge
                        previous[left] = vertex
                        changed = True
            if not changed:
                break
        terminal = -1
        for right in range(columns):
            if need[right] and (terminal < 0 or distances[rows + right] < distances[rows + terminal]):
                terminal = right
        vertex = rows + terminal
        volume = min(free[root], need[terminal])
        while vertex != root:
            predecessor = previous[vertex]
            if vertex < rows:
                volume = min(volume, allocation[vertex, predecessor - rows])
            vertex = predecessor
        vertex = rows + terminal
        while vertex != root:
            predecessor = previous[vertex]
            if vertex < rows:
                allocation[vertex, predecessor - rows] -= volume
            else:
                allocation[predecessor, vertex - rows] += volume
            vertex = predecessor
        free[root] -= volume
        need[terminal] -= volume
    potential = np.zeros(count, dtype=np.int64)
    for iteration in range(count):
        for left in range(rows):
            for right in range(columns):
                vertex = rows + right
                potential[vertex] = min(potential[vertex], potential[left] + cost[left, right])
                if allocation[left, right]:
                    potential[left] = min(potential[left], potential[vertex] - cost[left, right])
    left_prices = -potential[:rows]
    right_prices = potential[rows:]
    objective = (cost * allocation).sum()
    assert np.all(allocation.sum(axis=1) == supply) and np.all(allocation.sum(axis=0) == demand)
    assert np.all(left_prices.reshape((-1, 1)) + right_prices.reshape((1, -1)) <= cost)
    assert np.sum(left_prices * supply) + np.sum(right_prices * demand) == objective
    return objective, allocation, left_prices, right_prices
