"""Rate matching used in factory-count resource estimates.

The supply rate of the active factories is compared with the total demand, and
each port is limited to one state per epoch.  Routing geometry is ignored.
"""

import numpy as np


def bank_yields(counts):
    counts = np.asarray(counts, dtype=float)
    width = int(len(counts)).bit_length() - 1
    states = np.array([[(index >> (width - 1 - slot)) & 1 for slot in range(width)] for index in range(len(counts))])
    return (counts / counts.sum()) @ states


def rate_matching(left_counts, right_counts, demand, active=None):
    yields = np.concatenate([bank_yields(left_counts), bank_yields(right_counts)])
    if active is not None:
        yields = yields * np.asarray(active)
    return min(float(yields.sum()) / float(sum(demand)), min(1.0 / weight for weight in demand))
