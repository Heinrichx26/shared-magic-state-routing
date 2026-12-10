from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from math import comb

import numpy as np
from numba import njit

from capacity import cut_boundary, scenario_cut
from routing import Fabric, GraphBuilder, route


def add_factory(fabric, tile):
    index = fabric.tiles.index(tile)
    builder = GraphBuilder(fabric.graph.size)
    builder.links.extend(fabric.graph.links)
    tile_in = int(fabric.graph.head[fabric.tile_arcs[index] ^ 1])
    arc = builder.add(0, tile_in)
    sources = np.append(fabric.source_arcs, np.int32(arc))
    return Fabric(fabric.tiles, (*fabric.factory_tiles, tile), fabric.program_tiles, fabric.banks,
                  builder.build(), sources, fabric.tile_arcs, fabric.terminals, fabric.bridge_tiles, fabric.disabled_tiles)


def extend_supply(states, masses, probability):
    numerator, denominator = probability.as_integer_ratio()
    if sum(int(mass) for mass in masses) * denominator >= (1 << 60):
        raise OverflowError('Factory extension exceeds the integer capacity range.')
    extended = np.zeros((2 * len(states), states.shape[1] + 1), dtype=np.int64)
    extended[:, :-1] = np.repeat(states, 2, axis=0)
    extended[1::2, -1] = 1
    weights = np.array([int(mass) * coefficient for mass in masses
                        for coefficient in (denominator - numerator, numerator)], dtype=np.int64)
    return extended[weights > 0], weights[weights > 0]


@njit(cache=True, nogil=True)
def rank_profiles(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                  states, members, inputs, closed=None):
    accessible = np.zeros((len(states), len(inputs)), dtype=np.uint8)
    ranks = np.zeros(len(states), dtype=np.int64)
    agenda = np.empty(len(first), dtype=np.int32)
    seen = np.full(len(first), -1, dtype=np.int64)
    for scenario in range(len(states)):
        unavailable = closed[scenario] if closed is not None else None
        selected, remaining = route(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                                    states[scenario], members, closed=unavailable)
        ranks[scenario] = selected.sum()
        count = 0
        for index in range(len(terminals)):
            if members[index] and not selected[index]:
                agenda[count] = terminals[index]
                seen[terminals[index]] = scenario
                count += 1
        cursor = 0
        while cursor < count:
            vertex = agenda[cursor]
            cursor += 1
            arc = first[vertex]
            while arc >= 0:
                predecessor = head[arc]
                if predecessor != 0 and seen[predecessor] != scenario and remaining[arc ^ 1] > 0:
                    seen[predecessor] = scenario
                    agenda[count] = predecessor
                    count += 1
                arc = following[arc]
        for index in range(len(inputs)):
            accessible[scenario, index] = seen[inputs[index]] == scenario
    return ranks, accessible


def rank_and_gains(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                   states, masses, members, inputs, closed=None):
    ranks, accessible = rank_profiles(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                                      states, members, inputs, closed)
    return masses @ ranks, masses @ accessible


def exact_single_placement(fabric, candidates, states, masses, direction, probability=Fraction(1, 2), closed=None):
    programs = len(fabric.terminals)
    if len(direction) != programs or any(weight <= 0 for weight in direction):
        raise ValueError('The direction must specify a positive integer for each program.')
    if not 0 <= probability <= 1:
        raise ValueError('The new factory probability must be between zero and one.')
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError('Specify a nonempty list of distinct attachment tiles.')
    tile_index = {tile: index for index, tile in enumerate(fabric.tiles)}
    vertices = fabric.graph.head[fabric.tile_arcs[[tile_index[tile] for tile in candidates]] ^ 1]
    total = sum(int(mass) for mass in masses)
    expanded, expanded_masses = extend_supply(states, masses, probability)
    expanded_closed = None if closed is None else np.repeat(closed[masses > 0], 1 + int(0 < probability < 1), axis=0)
    upper = [Fraction(1, max(direction)) for _ in candidates]
    visited = set()
    history = []
    attempts = []

    def update(witness):
        members = np.zeros(programs, dtype=np.int64)
        members[list(witness)] = 1
        rank, gains = rank_and_gains(*fabric.arguments(), states, masses, members, vertices, closed)
        demand = sum(direction[index] for index in witness)
        for index, gain in enumerate(gains):
            value = (int(rank) + probability * int(gain)) / (total * demand)
            upper[index] = min(upper[index], value)
        history.append(dict(programs=witness, best_bound=str(max(upper)), base_rank=str(Fraction(int(rank), total))))
        visited.add(witness)

    update(tuple(range(programs)))
    while True:
        index = max(range(len(candidates)), key=upper.__getitem__)
        goal = upper[index]
        candidate = candidates[index]
        if goal == 0:
            return dict(tile=candidate, scale=goal, refinements=history, attempts=attempts,
                        site_upper_bounds=[str(value) for value in upper])
        augmented_fabric = add_factory(fabric, candidate)
        certificate = scenario_cut(augmented_fabric, expanded, expanded_masses, [goal * weight for weight in direction],
                                   expanded_closed)
        attempts.append(dict(tile=candidate, goal=str(goal), deficit=str(certificate['deficit'])))
        if certificate['feasible']:
            return dict(tile=candidate, scale=goal, refinements=history, attempts=attempts,
                        site_upper_bounds=[str(value) for value in upper])
        witness = tuple(certificate['witness'])
        assert witness and witness not in visited
        update(witness)
        assert upper[index] < goal


def expand_portfolio(states, masses, probability, count, closed=None):
    for _ in range(count):
        if closed is not None:
            closed = np.repeat(closed[masses > 0], 1 + int(0 < probability < 1), axis=0)
        states, masses = extend_supply(states, masses, probability)
    return states, masses, closed


def with_factories(fabric, candidates, portfolio):
    for index in portfolio:
        fabric = add_factory(fabric, candidates[index])
    return fabric


def exact_portfolio(fabric, candidates, budget, states, masses, direction, probability=Fraction(1, 2),
                    closed=None, max_evaluated=None, *, joint_ready=None):
    if not 1 <= budget <= len(candidates) or not 0 <= probability <= 1:
        raise ValueError('The budget and success probability must be feasible.')
    if len(direction) != len(fabric.terminals) or any(weight <= 0 for weight in direction):
        raise ValueError('The direction must specify a positive integer for each program.')
    if len(set(candidates)) != len(candidates):
        raise ValueError('Candidate attachment tiles must be distinct.')
    if max_evaluated is not None and max_evaluated < 1:
        raise ValueError('The evaluation limit must be positive.')
    tile_index = {tile: index for index, tile in enumerate(fabric.tiles)}
    vertices = fabric.graph.head[fabric.tile_arcs[[tile_index[tile] for tile in candidates]] ^ 1]
    normalizer = sum(int(mass) for mass in masses)
    if joint_ready is None:
        extended, extended_masses, extended_closed = expand_portfolio(states, masses, probability, budget, closed)
        gain_masses = masses
    else:
        indicator = np.asarray(joint_ready, dtype=np.int64)
        if indicator.shape != (len(states),) or not np.isin(indicator, [0, 1]).all():
            raise ValueError('Each scenario must specify one shared readiness indicator.')
        extended = np.column_stack((states, np.repeat(indicator[:, None], budget, axis=1)))
        extended_masses, extended_closed = masses, closed
        gain_masses = masses * indicator
        probability = Fraction(1)  # A threshold crossing makes all selected additions ready.
    limit = Fraction(1, max(direction))
    checked, constraints, attempts = {}, {}, []
    incumbent, incumbent_portfolio = Fraction(-1), None
    success, odds = probability.as_integer_ratio()
    law_denominator = odds ** budget
    truncated = [[sum(min(room, hits) * comb(size, hits) * success ** hits * (odds - success) ** (size - hits)
                      for hits in range(size + 1)) * odds ** (budget - size) for size in range(budget + 1)]
                 for room in range(budget + 1)]
    sentinel = 1 << len(candidates)

    def update(witness):
        if witness in constraints:
            return
        members = np.zeros(len(direction), dtype=np.int64)
        members[list(witness)] = 1
        ranks, accessible = rank_profiles(*fabric.arguments(), states, members, vertices, closed)
        room = np.minimum(budget, len(witness) - ranks)
        packed = np.packbits(accessible, axis=1, bitorder='little')
        profiles = Counter()
        for remaining, row, mass in zip(room, packed, gain_masses):
            mask = int.from_bytes(row.tobytes(), 'little')
            if remaining and mask and mass:
                profiles[(int(remaining), mask)] += int(mass)
        denominator = normalizer * sum(direction[index] for index in witness) * law_denominator
        constraints[witness] = int(masses @ ranks) * law_denominator, profiles, denominator

    def bound(selected, start):
        remaining = budget - len(selected)
        used = sum(1 << index for index in selected)
        suffix = sentinel - (1 << start)
        estimate = limit
        for base, profiles, denominator in constraints.values():
            extra = sum(mass * truncated[room][(mask & used).bit_count() + min(remaining, (mask & suffix).bit_count())]
                        for (room, mask), mass in profiles.items())
            estimate = min(estimate, Fraction(base + extra, denominator))
        return estimate

    frontier = []
    serial = count()

    def push(selected, start):
        estimate = bound(selected, start)
        if estimate > incumbent:
            heappush(frontier, (-estimate, -len(selected), next(serial), selected, start, len(constraints)))

    update(tuple(range(len(direction))))
    push((), 0)
    unresolved = None
    while frontier:
        negative, _, _, selected, start, version = heappop(frontier)
        if -negative <= incumbent:
            break
        if version < len(constraints):
            push(selected, start)
            continue
        if len(selected) < budget:
            last = len(candidates) - (budget - len(selected))
            for index in range(start, last + 1):
                push((*selected, index), index + 1)
            continue
        if max_evaluated is not None and len(checked) >= max_evaluated:
            unresolved = -negative
            break
        target = with_factories(fabric, candidates, selected)
        exact = cut_boundary(target, extended, extended_masses, direction, extended_closed, upper=-negative)
        checked[selected] = exact['scale']
        attempts.append(dict(portfolio=selected, upper=str(-negative), exact=str(exact['scale']),
                             queries=len(exact['iterations'])))
        if exact['scale'] > incumbent:
            incumbent = exact['scale']
            incumbent_portfolio = selected
        for iteration in exact['iterations']:
            if iteration['deficit'] != '0':
                update(tuple(iteration['witness']))
    return dict(portfolio=incumbent_portfolio, scale=incumbent, upper=incumbent if unresolved is None else unresolved,
                complete=unresolved is None, evaluated=checked,
                attempts=attempts, coalitions=sorted(constraints), generated_nodes=next(serial))
