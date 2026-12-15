"""One-epoch storage at a teleportation hub, with exact transport and matching."""

from functools import lru_cache
from itertools import product
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def graph(width, topology):
    full = (1 << width) - 1
    if topology == 'pool':
        return (full,) * width
    if topology == 'ring':
        return tuple((1 << index) | (1 << ((index + 1) % width)) for index in range(width))
    if topology == 'line':
        return tuple((7 << index >> 1) & full for index in range(width))
    if topology == 'split':
        left = (1 << (width // 2)) - 1
        return tuple((left if index < width // 2 else full ^ left) |
                     ((1 << (width // 2)) if index == 0 else 0) for index in range(width))
    raise ValueError(topology)


@lru_cache(None)
def subsets(mask):
    return tuple(index for index in range(mask + 1) if index & mask == index)


@lru_cache(None)
def matches(edges, stored, fresh, links):
    if links == 0:
        return ((0, 0, 0),)
    bit = links & -links
    others = links ^ bit
    actions = set(matches(edges, stored, fresh, others))
    adjacent = edges[bit.bit_length() - 1]
    for age, supply in enumerate((stored, fresh)):
        available = adjacent & supply
        while available:
            source = available & -available
            available ^= source
            old = source if age == 0 else 0
            new = source if age == 1 else 0
            for served, history, current in matches(edges, stored ^ old, fresh ^ new, others):
                actions.add((served | bit, history | old, current | new))
    return tuple(sorted(actions))


def matrix(edges):
    size = 1 << len(edges)
    return np.asarray([[max(served.bit_count() for served, _, _ in matches(edges, 0, fresh, links))
                        for links in range(size)] for fresh in range(size)], dtype=float)


def independent(probs):
    return np.array([np.prod([prob if mask & (1 << index) else 1 - prob
                              for index, prob in enumerate(probs)]) for mask in range(1 << len(probs))])


@lru_cache(None)
def constraint_matrix(rows, columns):
    return csr_matrix(np.vstack([np.repeat(np.eye(rows), columns, axis=1),
                                 np.tile(np.eye(columns), (1, rows))]))


def transport(cost, row, column, strict=False):
    constraints = constraint_matrix(*cost.shape)
    target = np.r_[row, column]
    options = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10) if strict else None
    solution = linprog(cost.ravel(), A_eq=constraints, b_eq=target, method='highs', options=options)
    assert solution.success and abs(solution.fun - target @ solution.eqlin.marginals) < 1e-8
    assert np.max(abs(constraints @ solution.x - target)) < 1e-8
    assert np.max(constraints.T @ solution.eqlin.marginals - cost.ravel()) < 1e-8
    return solution.fun, solution.x.reshape(cost.shape)


class Hub:
    def __init__(self, edges, factories, links):
        self.edges = edges
        self.factory = factories
        self.link = links
        self.size = len(links)
        self.rank = matrix(edges)
        self.product = float(factories @ self.rank @ links)
        self.immediate, self.adverse = transport(self.rank, factories, links)
        self.states = tuple(product(range(self.size), repeat=3))
        self.reward = np.full((self.size ** 3, self.size), -np.inf)
        for index, (stored, fresh, ready) in enumerate(self.states):
            for served, _, used in matches(edges, stored, fresh, ready):
                residual = fresh ^ used
                self.reward[index, residual] = max(self.reward[index, residual], served.bit_count())

    def backup(self, value, law=None):
        action = self.reward + value[None, :]
        scores = action.max(axis=1).reshape((self.size,) * 3)
        if law is not None:
            return (scores * law).sum(axis=(1, 2)), None
        minima, laws = zip(*(transport(table, self.factory, self.link) for table in scores))
        return np.array(minima), np.asarray(laws)

    def solve(self, steps, tolerance=1e-8):
        value = np.zeros(self.size)
        fixed = np.zeros(self.size)
        lower, upper = 0., float(len(self.edges))
        history = []
        for iteration in range(steps):
            updated, plans = self.backup(value)
            delta = updated - value
            assert delta.min() >= lower - 1e-8 and delta.max() <= upper + 1e-8
            lower, upper = delta.min(), delta.max()
            fixed_next, _ = self.backup(fixed, self.adverse)
            history.append([float(lower), float(upper), float(max(fixed_next - fixed))])
            fixed = fixed_next - fixed_next[0]
            if upper - lower <= tolerance and iteration >= 2:
                break
            value = updated - updated[0]
        assert lower + 1e-6 >= max(self.product, self.immediate)
        assert history[-1][2] + 1e-6 >= lower
        return dict(bias=value.tolist(), trajectory=history, lower=float(lower), upper=float(upper),
                    steps=len(history), stationary_upper=history[-1][2],
                    immediate=self.immediate, independent=self.product,
                    distinct_laws=len({tuple(plan.round(9).flat) for plan in plans}))


def binomial(width, probability):
    return np.array([comb(width, number) * probability ** number * (1-probability) ** (width-number)
                     for number in range(width + 1)])


def reverse_law(row, column):
    left = np.r_[0, row.cumsum()]
    right = np.r_[0, column[::-1].cumsum()]
    return np.maximum(0, np.minimum(left[1:, None], right[None, 1:]) -
                      np.maximum(left[:-1, None], right[None, :-1]))[:, ::-1]


def pool_rate(law):
    size = len(law)
    reward = np.zeros(size)
    transition = np.zeros((size, size))
    for old, new, ready in product(range(size), repeat=3):
        saved = max(0, new - max(0, ready - old))
        transition[old, saved] += law[new, ready]
        reward[old] += law[new, ready] * min(old + new, ready)
    potential = np.zeros(size)
    for _ in range(2048):
        changed = reward + transition @ potential
        increments = changed - potential
        if np.ptp(increments) < 1e-11:
            return float(np.mean(increments))
        potential = changed - changed[0]
    raise ArithmeticError('Transient bounds have not converged')
