"""Certified service from any number of banks via routing-matroid flats."""

from fractions import Fraction
from itertools import combinations
from math import lcm

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def rank_two_flats(rank, outputs):
    full = (1 << outputs) - 1
    total = rank(full)
    if total == 0:
        return ((0, full),)
    if total > 2:
        raise ValueError('At most two simultaneously serviceable ports are required.')
    loops, classes = 0, []
    for output in range(outputs):
        member = 1 << output
        if rank(member) == 0:
            loops |= member
        elif total == 2:
            for index, (representative, members) in enumerate(classes):
                if rank(representative | member) == 1:
                    classes[index] = representative, members | member
                    break
            else:
                classes.append((member, member))
    return ((0, loops), *((1, loops | members) for _, members in classes), (total, full))


def flat_rank(flats, ready):
    return min(value + (ready & ~members).bit_count() for value, members in flats)


def routing_flats(rank, outputs):
    full = (1 << outputs) - 1
    total = rank(full)
    if total <= 2:
        return rank_two_flats(rank, outputs)
    result = {(total, full)}
    for size in range(total):
        for basis in combinations(range(outputs), size):
            mask = sum(1 << index for index in basis)
            if rank(mask) == size:
                closure = sum(1 << index for index in range(outputs) if rank(mask | (1 << index)) == size)
                result.add((size, closure))
    return tuple(sorted(result))


def compress_banks(counts, banks):
    records = []
    for bank in banks:
        histogram = {}
        for ready, count in counts.items():
            pattern = ready & bank
            histogram[pattern] = histogram.get(pattern, 0) + count
        records.append(tuple(sorted(histogram.items())))
    return tuple(records)


def certified_minimum(flats, records, *, details=False):
    """Compute a rational optimum in units of the integer bank counts."""
    if not records or any(not bank or any(count <= 0 for _, count in bank) for bank in records):
        raise ValueError('Each bank must have positive mass on its listed support.')
    total = sum(count for _, count in records[0])
    if any(sum(count for _, count in bank) != total for bank in records):
        raise ValueError('Bank counts must have a common denominator.')
    fixed, varying = 0, []
    for bank in records:
        if len(bank) == 1:
            fixed |= bank[0][0]
        else:
            varying.append(bank)
    if not varying:
        value = Fraction(total * flat_rank(flats, fixed))
        return (value, {'variables': 0, 'constraints': 0, 'dual': [], 'flat_masses': []}) if details else value

    blocks = len(varying)
    patterns = [ready for bank in varying for ready, _ in bank]
    counts = [count for bank in varying for _, count in bank]
    offsets = np.cumsum([0, *(len(bank) for bank in varying)])
    costs = [rank + (fixed & ~members).bit_count() for rank, members in flats]
    num_flats, num_patterns = len(flats), len(patterns)
    row_ids, column_ids, coefficients = [], [], []
    for index, (_, members) in enumerate(flats):
        for bank_index in range(blocks):
            constraint = num_patterns + index * blocks + bank_index
            row_ids.append(constraint)
            column_ids.append(index)
            coefficients.append(-1)
            for pattern_index in range(offsets[bank_index], offsets[bank_index + 1]):
                variable = len(costs)
                row_ids.extend((pattern_index, constraint))
                column_ids.extend((variable, variable))
                coefficients.extend((1, 1))
                costs.append((patterns[pattern_index] & ~members).bit_count())
    size = (num_patterns + num_flats * blocks, len(costs))
    equalities = coo_matrix((coefficients, (row_ids, column_ids)), shape=size, dtype=np.int64).tocsr()
    rhs = np.asarray(counts + [0] * (num_flats * blocks), dtype=np.int64)
    result = linprog(costs, A_eq=equalities, b_eq=rhs, bounds=(0, None), method='highs')
    if not result.success:
        raise RuntimeError(result.message)

    primal, primal_denominator = rational_vector(result.x)
    dual, dual_denominator = rational_vector(result.eqlin.marginals)
    coefficients = np.asarray(costs, dtype=np.int64)
    assert np.all(primal >= 0) and np.array_equal(equalities @ primal, rhs * primal_denominator)
    assert np.all(equalities.T @ dual <= coefficients * dual_denominator)
    upper = Fraction(int(coefficients @ primal), primal_denominator)
    lower = Fraction(int(rhs @ dual), dual_denominator)
    assert lower == upper, (lower, upper)
    if details:
        return lower, dict(variables=size[1], constraints=size[0],
                           dual=[str(Fraction(int(value), dual_denominator)) for value in dual],
                           flat_masses=[str(Fraction(int(value), primal_denominator)) for value in primal[:num_flats]])
    return lower


def rational_vector(numbers):
    values = [Fraction(float(number)).limit_denominator(16384) for number in numbers]
    denominator = lcm(*(number.denominator for number in values))
    bound = sum(abs(int(number * denominator)) for number in values)
    if max(denominator, bound) >= 2**40:
        raise ArithmeticError('Rational reconstruction exceeded the integer verification range.')
    return np.asarray([int(number * denominator) for number in values], dtype=np.int64), denominator
