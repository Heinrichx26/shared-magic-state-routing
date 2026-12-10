"""Port-independent enumeration for two banks with arbitrary two-output histograms."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import gcd

import numpy as np

from capacity import cut_boundary


@lru_cache(maxsize=None)
def tree_orders(height, width):
    graph_edges = list(product(range(height), range(width)))
    orders = []
    for support in combinations(graph_edges, height + width - 1):
        pending = set(support)
        order = []
        while pending:
            row_degree = [sum(row == start for start, _ in pending) for row in range(height)]
            col_degree = [sum(column == end for _, end in pending) for column in range(width)]
            leaf = next(((row, column) for row, column in sorted(pending)
                         if row_degree[row] == 1 or col_degree[column] == 1), None)
            if leaf is None:
                break
            row, column = leaf
            order.append((row, column, row_degree[row] == 1))
            pending.remove(leaf)
        if not pending:
            orders.append(order)
    assert len(orders) == height**(width-1) * width**(height-1)
    return orders


def normalized_counts(left, right):
    if any(len(counts) != 4 or any(int(entry) != entry or entry < 0 for entry in counts)
           or not sum(counts) for counts in (left, right)):
        raise ValueError('Supply four nonnegative integer counts of positive total per bank.')
    left, right = [int(entry) for entry in left], [int(entry) for entry in right]
    divisor = gcd(sum(left), sum(right))
    return ([entry * (sum(right) // divisor) for entry in left],
            [entry * (sum(left) // divisor) for entry in right])


def ranked_support(cells):
    for (first, second), (other, opposite) in combinations(cells, 2):
        if first == other or second == opposite:
            continue
        if ((first & other == first and second & opposite == opposite) or
                (first & other == other and second & opposite == second)):
            return False
    return True


def candidate_couplings(left, right, prune=True):
    row_counts, col_counts = normalized_counts(left, right)
    pinned = np.zeros((4, 4), dtype=np.int64)
    for corner in (0, 3):
        mass = min(row_counts[corner], col_counts[corner])
        pinned[corner, corner] = mass
        row_counts[corner] -= mass
        col_counts[corner] -= mass
    rows = [row for row in range(4) if row_counts[row]]
    columns = [column for column in range(4) if col_counts[column]]
    if not rows:
        yield pinned
        return
    unique = set()
    for order in tree_orders(len(rows), len(columns)):
        remaining_rows, remaining_cols = row_counts.copy(), col_counts.copy()
        coupling = pinned.copy()
        for local_row, local_col, row_leaf in order:
            row, column = rows[local_row], columns[local_col]
            mass = remaining_rows[row] if row_leaf else remaining_cols[column]
            if mass > min(remaining_rows[row], remaining_cols[column]):
                break
            coupling[row, column] += mass
            remaining_rows[row] -= mass
            remaining_cols[column] -= mass
        else:
            assert not any(remaining_rows) and not any(remaining_cols)
            identity = coupling.tobytes()
            if identity not in unique:
                unique.add(identity)
                if not prune or ranked_support(zip(*np.nonzero(coupling))):
                    yield coupling


def asymmetric_capacity(fabric, left, right, demand):
    if len(fabric.source_arcs) != 4:
        raise ValueError('Two successive banks of two sources are required.')
    patterns = np.asarray(list(product((0, 1), repeat=4)), dtype=np.int64)
    certificates = []
    for coupling in candidate_couplings(left, right):
        masses = coupling.ravel()
        positive = masses > 0
        record = cut_boundary(fabric, patterns[positive], masses[positive], demand)
        certificates.append(dict(rate=str(record['scale']), cuts=record['iterations'],
                                 coupling=coupling.tolist(), support=int(positive.sum())))
    return min(Fraction(unit['rate']) for unit in certificates), certificates
