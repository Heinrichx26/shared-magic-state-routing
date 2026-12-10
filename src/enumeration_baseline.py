"""Guarantee by explicit enumeration of port groups.

Every nonempty group receives its rank table from maximum flows on all joint
patterns, followed by either the exact transport problem or a generic linear
program over joint laws with the two bank histograms as constraints.
"""

from fractions import Fraction
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from bank_transport import transport
from telemetry_study import costs_for


def enumerate_groups(fabric, left, right, demand, generic_groups=0):
    start = perf_counter()
    costs, _ = costs_for(fabric, 2)
    tables = perf_counter() - start
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    start = perf_counter()
    least = None
    for mask, matrix in enumerate(costs[1:], 1):
        value, *_ = transport(matrix, left, right)
        load = sum(weight for port, weight in enumerate(demand) if mask >> port & 1)
        rate = Fraction(int(value), int(left.sum()) * load)
        least = rate if least is None else min(least, rate)
    transports = perf_counter() - start
    rows, cols = len(left), len(right)
    equality = np.vstack([np.kron(np.eye(rows), np.ones(cols)), np.kron(np.ones(rows), np.eye(cols))])
    start = perf_counter()
    for matrix in costs[1:1 + generic_groups]:
        answer = linprog(matrix.ravel().astype(float), A_eq=equality, b_eq=np.r_[left, right],
                         bounds=(0, None), method='highs')
        assert answer.success
    generic = (perf_counter() - start) / max(generic_groups, 1)
    return least, dict(groups=len(costs) - 1, rank_tables=tables, transports=transports,
                       generic_lp_per_group=generic)
