from fractions import Fraction
from functools import reduce
from math import comb, gcd, lcm

import numpy as np
from numba import njit

from routing import GraphBuilder, minimum_cut, route


def independent_supply(count, success=Fraction(1, 2), common=Fraction(0)):
    numerator, denominator = success.as_integer_ratio()
    shared, mix = common.as_integer_ratio()
    total = denominator ** count
    states = np.array([[(mask >> slot) & 1 for slot in range(count)] for mask in range(1 << count)], dtype=np.int64)
    masses = []
    for state in states:
        ready = int(state.sum())
        mass = (mix - shared) * numerator ** ready * (denominator - numerator) ** (count - ready)
        if ready == 0:
            mass += shared * (denominator - numerator) * (total // denominator)
        if ready == count:
            mass += shared * numerator * (total // denominator)
        masses.append(mass)
    divisor = reduce(gcd, masses)
    if sum(masses) // divisor >= (1 << 60):
        raise OverflowError('Exact scenario counts exceed the integer capacity range.')
    masses = np.array([mass // divisor for mass in masses], dtype=np.int64)
    return states[masses > 0], masses[masses > 0]


def mix_closures(fabric, states, masses, events):
    if sum(probability for _, probability in events) != 1 or any(probability <= 0 for _, probability in events):
        raise ValueError('Closure probabilities must be positive and sum to one.')
    denominator = lcm(*(probability.denominator for _, probability in events))
    factors = [int(probability * denominator) for _, probability in events]
    divisor = reduce(gcd, factors)
    if sum(int(mass) for mass in masses) * (sum(factors) // divisor) >= (1 << 60):
        raise OverflowError('Joint scenario weights exceed the integer capacity range.')
    by_tile = {tile: index for index, tile in enumerate(fabric.tiles)}
    closed = np.zeros((len(events), len(fabric.tiles)), dtype=np.uint8)
    for index, (blocked, _) in enumerate(events):
        closed[index, [by_tile[tile] for tile in blocked]] = 1
    return (np.concatenate([states] * len(events), axis=0),
            np.concatenate([masses * (factor // divisor) for factor in factors]),
            np.repeat(closed, len(states), axis=0))


@njit(cache=True, nogil=True)
def rank_sums(first, following, head, capacity, source_arcs, tile_arcs, terminals, states, masses, closed=None):
    sums = np.zeros(1 << len(terminals), dtype=np.int64)
    for mask in range(1, len(sums)):
        weights = np.array([(mask >> program) & 1 for program in range(len(terminals))], dtype=np.int64)
        for index in range(len(states)):
            unavailable = closed[index] if closed is not None else None
            selected, _ = route(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                                states[index], weights, closed=unavailable)
            sums[mask] += masses[index] * selected.sum()
    return sums


def boundary_from_ranks(ranks, normalizer, direction):
    if any(weight <= 0 for weight in direction):
        raise ValueError('Supply-normalized direction components must be positive.')
    candidates = []
    for mask, rank in enumerate(ranks[1:], start=1):
        mass = sum(weight for program, weight in enumerate(direction) if mask & (1 << program))
        candidates.append((Fraction(int(rank), normalizer * mass), mask))
    scale = min(value for value, _ in candidates)
    masks = [mask for value, mask in candidates if value == scale]
    complete = Fraction(int(ranks[-1]), normalizer)
    individual = [Fraction(int(ranks[1 << program]), normalizer) for program in range(len(direction))]
    full_scale = complete / sum(direction)
    loose_scale = min([full_scale] + [rate / weight for rate, weight in zip(individual, direction)])
    return dict(scale=scale, masks=masks, ranks=ranks, denominator=normalizer,
                full_rank=complete, loose_scale=loose_scale, individual=individual)


def radial_boundary(fabric, states, masses, direction, closed=None):
    return boundary_from_ranks(rank_sums(*fabric.arguments(), states, masses, closed), int(sum(masses)), direction)


def two_bank_upper(programs, left, right, crossing, direction, success=Fraction(1, 2), common=Fraction(0)):
    numerator, denominator = success.as_integer_ratio()
    left_masses = [comb(left, amount) * numerator ** amount * (denominator - numerator) ** (left - amount)
                   for amount in range(left + 1)]
    right_masses = [comb(right, amount) * numerator ** amount * (denominator - numerator) ** (right - amount)
                    for amount in range(right + 1)]
    rank_total = [0, 0, 0]
    for supply_left, mass_left in enumerate(left_masses):
        for supply_right, mass_right in enumerate(right_masses):
            mass = mass_left * mass_right
            rank_total[0] += mass * min(programs, supply_left + min(crossing, supply_right))
            rank_total[1] += mass * min(programs, supply_right + min(crossing, supply_left))
            rank_total[2] += mass * min(2 * programs, supply_left + supply_right,
                                        supply_right + programs + crossing, supply_left + programs + crossing)
    ranks = [Fraction(value, denominator ** (left + right)) for value in rank_total]
    all_ready = [min(programs, left + min(crossing, right)), min(programs, right + min(crossing, left)),
                 min(2 * programs, left + right, right + programs + crossing, left + programs + crossing)]
    ranks = [(1 - common) * rank + common * success * ready for rank, ready in zip(ranks, all_ready)]
    demands = [sum(direction[:programs]), sum(direction[programs:]), sum(direction)]
    return min(rank / demand for rank, demand in zip(ranks, demands))


def scenario_cut(fabric, states, masses, rates, closed=None):
    denom = lcm(*(value.denominator for value in rates))
    total = sum(int(mass) for mass in masses)
    requested = [int(value * denom) * total for value in rates]
    if (total * denom * max(1, len(fabric.factory_tiles)) + sum(requested)) >= (1 << 61):
        raise OverflowError('Scenario cut exceeds signed integer range.')
    size = fabric.graph.size - 1
    first_terminal = 1 + len(states) * size
    sink = first_terminal + len(rates)
    builder = GraphBuilder(sink + 1)
    factory_arcs = {int(arc // 2): index for index, arc in enumerate(fabric.source_arcs)}
    tile_arcs = {int(arc // 2): index for index, arc in enumerate(fabric.tile_arcs)} if closed is not None else {}
    for position, (state, mass) in enumerate(zip(states, masses)):
        offset = position * size
        multiple = denom * int(mass)
        for index, (tail, head, capacity) in enumerate(fabric.graph.links):
            if index in factory_arcs and not state[factory_arcs[index]]:
                continue
            if index in tile_arcs and closed[position, tile_arcs[index]]:
                continue
            builder.add(tail + offset if tail else 0, head + offset, capacity * multiple)
        for program, terminal in enumerate(fabric.terminals):
            builder.add(int(terminal) + offset, first_terminal + program, multiple)
    for program, demand in enumerate(requested):
        builder.add(first_terminal + program, sink, demand)
    graph = builder.build()
    value, reachable = minimum_cut(graph.first, graph.following, graph.head, graph.capacity, sink)
    witness = [program for program in range(len(rates)) if not reachable[first_terminal + program]]
    return dict(deficit=Fraction(sum(requested) - int(value), total * denom), witness=witness,
                vertices=graph.size, arcs=len(graph.links), feasible=int(value) == sum(requested))


def cut_boundary(fabric, states, masses, direction, closed=None, upper=None):
    if any(weight <= 0 for weight in direction):
        raise ValueError('The direction must be strictly positive.')
    scale = min(Fraction(1, weight) for weight in direction)
    if upper is not None:
        scale = min(scale, upper)
    last_witness = []
    history = []
    while True:
        cut = scenario_cut(fabric, states, masses, [scale * weight for weight in direction], closed)
        history.append(dict(scale=str(scale), deficit=str(cut['deficit']), witness=cut['witness']))
        if cut['feasible']:
            return dict(scale=scale, witness=last_witness, iterations=history, vertices=cut['vertices'], arcs=cut['arcs'])
        last_witness = cut['witness']
        demand = sum(direction[index] for index in last_witness)
        improved = scale - cut['deficit'] / demand
        assert 0 <= improved < scale
        scale = improved
