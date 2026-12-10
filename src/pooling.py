from fractions import Fraction
from math import ceil, sqrt

import numpy as np
from scipy.stats import binom


def survival(banksize, reserve, crossing, success):
    support = np.arange(2 * banksize + 1)
    shortage = banksize - support
    required = np.maximum.reduce([np.zeros_like(support), np.full_like(support, banksize - reserve - crossing),
                                  banksize + shortage - 2 * reserve])
    available = shortage <= reserve + crossing
    return float(binom.pmf(support, 2 * banksize, success) @ (available * binom.sf(required - 1, 2 * banksize, success)))


def minimum_reserve(banksize, crossing, mixture, level):
    lower, upper = -1, banksize
    while upper - lower > 1:
        midpoint = (lower + upper) // 2
        probability = sum(mass * survival(banksize, midpoint, crossing, success) for success, mass in mixture)
        if probability >= level:
            upper = midpoint
        else:
            lower = midpoint
    return upper


def rational_survival(banksize, reserve, crossing):
    from math import comb
    favorable = 0
    for left in range(2 * banksize + 1):
        for right in range(2 * banksize + 1):
            if left + right + 2 * reserve >= 2 * banksize and min(left, right) + reserve + crossing >= banksize:
                favorable += comb(2 * banksize, left) * comb(2 * banksize, right)
    return Fraction(favorable, 2 ** (4 * banksize))


def pooling_sweep(sizes):
    rows = []
    for size in sizes:
        for channel, mixture in [('independent', [(.5, 1.0)]), ('common_rate', [(.40, .5), (.60, .5)])]:
            for service in (.95, .99):
                for label, crossing in [('separate', 0), ('one', 1), ('sqrt_half', ceil(.5 * sqrt(size))),
                                       ('sqrt_one', ceil(sqrt(size))), ('unlimited', size)]:
                    bank = size // 2
                    reserve = minimum_reserve(bank, crossing, mixture, service)
                    coverage = sum(mass * survival(bank, reserve, crossing, probability) for probability, mass in mixture)
                    before = sum(mass * survival(bank, reserve - 1, crossing, probability) for probability, mass in mixture) if reserve else 0.
                    assert before < service <= coverage
                    rows.append(dict(programs=size, supply=channel, service=service, crossing_kind=label,
                                     crossing=crossing, reserve_total=2 * reserve, coverage=coverage,
                                     coverage_with_one_less_per_bank=before, private_reserve=size))
    return rows
