"""Worst-case service under block second-moment information.

The joint ready set is constrained by every single-output yield and every pairwise
co-success probability inside a bank, which is the information used by
block-covariance distributionally robust formulations.  The least expected
routing rank of each port group is a linear program over joint patterns.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog


def moment_constraints(patterns, left_counts, right_counts):
    patterns = np.asarray(patterns, dtype=np.int64)
    left_counts = np.asarray(left_counts, dtype=float)
    right_counts = np.asarray(right_counts, dtype=float)
    left_width = int(len(left_counts)).bit_length() - 1
    right_width = int(len(right_counts)).bit_length() - 1
    left_states = patterns[::len(right_counts), :left_width]
    right_states = patterns[:len(right_counts), left_width:]
    blocks = [(range(left_width), left_states, left_counts / left_counts.sum()),
              (range(left_width, left_width + right_width), right_states, right_counts / right_counts.sum())]
    rows, values = [np.ones(len(patterns))], [1.0]
    for columns, states, law in blocks:
        columns = list(columns)
        for local, column in enumerate(columns):
            rows.append(patterns[:, column].astype(float))
            values.append(float(law @ states[:, local]))
        for first, second in combinations(range(len(columns)), 2):
            rows.append((patterns[:, columns[first]] * patterns[:, columns[second]]).astype(float))
            values.append(float(law @ (states[:, first] * states[:, second])))
    return np.vstack(rows), np.asarray(values)


def moment_guarantee(costs, patterns, left_counts, right_counts, demand):
    constraints, values = moment_constraints(patterns, left_counts, right_counts)
    flat = np.asarray(costs, dtype=float).reshape(len(costs), -1)
    least = None
    for mask in range(1, len(flat)):
        load = sum(weight for port, weight in enumerate(demand) if mask >> port & 1)
        answer = linprog(flat[mask], A_eq=constraints, b_eq=values, bounds=(0, None), method='highs')
        if not answer.success:
            raise RuntimeError(answer.message)
        rate = answer.fun / load
        if least is None or rate < least[0]:
            least = (rate, mask)
    return least
