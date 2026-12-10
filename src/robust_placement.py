from fractions import Fraction

from dependence import nested_supply
from placement import exact_portfolio


def exact_robust_portfolio(fabric, candidates, budget, factory_marginals, direction,
                           new_factory_marginal=Fraction(1, 2), max_evaluated=None):
    """Optimize equal-yield candidate attachments with arbitrary supply dependence."""
    q = [Fraction(value) for value in factory_marginals]
    q_new = Fraction(new_factory_marginal)
    if len(q) != len(fabric.source_arcs) or any(not 0 <= value <= 1 for value in [*q, q_new]):
        raise ValueError('Specify a valid marginal probability for every factory.')
    states, masses = nested_supply([*q, q_new])
    search = exact_portfolio(fabric, candidates, budget, states[:, :-1], masses, direction,
                             max_evaluated=max_evaluated, joint_ready=states[:, -1])
    return search, states, masses
