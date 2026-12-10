from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from numba import njit

from inputs import circuit_mix, mixtures
from routing import bank_fabric, route
from simulation import (POLICIES, arrival_trace, circuit_run, queue_metrics, queue_run, static_arguments,
                        supply_trace)


@njit(cache=True, nogil=True)
def scenario_ranks(first, following, head, capacity, source_arcs, tile_arcs, terminals, states):
    table = np.zeros((len(states), 1 << len(terminals)), dtype=np.int16)
    for mask in range(1, table.shape[1]):
        weights = np.array([(mask >> program) & 1 for program in range(len(terminals))], dtype=np.int64)
        for index, ready in enumerate(states):
            selected, _ = route(first, following, head, capacity, source_arcs, tile_arcs, terminals, ready, weights)
            table[index, mask] = selected.sum()
    return table


def iid_scale(table, counts, probability, direction):
    factories = int(counts.max())
    masses = probability ** counts * (1 - probability) ** (factories - counts)
    assert abs(masses.sum() - 1) < 1e-12
    expected = masses @ table
    demands = np.array([sum(value for index, value in enumerate(direction) if mask & (1 << index))
                        for mask in range(1, len(expected))])
    return float(np.min(expected[1:] / demands))


def queue_scenarios(table, counts, direction, calibrated, full):
    base = iid_scale(table, counts, .5, direction)
    assert abs(base - 127 / 768) < 1e-12
    rows = []

    def add(name, relative, probability=.5, scale=None, common=0., burst=False, reserve=0, stages=False):
        reference = base if scale is None else scale
        rows.append(dict(name=name, load=relative, rate_scale=reference * relative, probability=probability,
                         common=common, burst=burst, reserve=reserve, stages=stages, reference_scale=reference))

    for load in ((.72, .90, .98, 1.12, 1.28) if full else (.90, 1.12)):
        add(f'load_{load:.2f}', load)
    add('buffer_one', 1.12, reserve=1)
    add('buffer_three', 1.12, reserve=3)
    add('burst', .90, burst=True)
    add('spatial_common', .90, common=.25)
    marginal = .5 / (1 + np.sqrt(.5))
    reference = iid_scale(table, counts, marginal, direction)
    add('two_stage', .90, scale=reference, stages=True)
    add('two_stage_iid_control', .90, marginal, reference)
    if full:
        for probability in (.01, .10, .20):
            add(f'published_rounded_{probability:.2f}', .9, probability, iid_scale(table, counts, probability, direction))
        for record in calibrated:
            if record['physical_error'] == .001 and record['gap_bin_min'] == 40:
                probability = record['yield_per_attempt']
                add('archive_distance_' + str(record['fault_distance']), .9, probability,
                    iid_scale(table, counts, probability, direction))
    return rows


def queue_trial(task, args, direction, frames, warmup):
    scenario, seed = task
    rates = np.asarray(direction) * scenario['rate_scale']
    arrivals = arrival_trace(frames, rates, seed, scenario['burst'])
    supply = supply_trace(frames, len(args[4]), seed, scenario['probability'], scenario['common'], two_stage=scenario['stages'])
    records = []
    for policy in range(6):
        raw = queue_run(*args, arrivals, supply, warmup, policy, scenario['reserve'])
        metrics = queue_metrics(raw, arrivals, warmup)
        records.append(dict(**scenario, seed=seed, policy=POLICIES[policy], frames=frames, warmup=warmup,
                            target_rates=rates.tolist(), offered_states=float(supply[warmup:].sum() / (frames - warmup)), **metrics))
    return records


def run_queues(full, design, calibrated, workers):
    settings = design['full' if full else 'smoke']
    fabric = bank_fabric(bridges=1)
    states = np.array([[(mask >> index) & 1 for index in range(8)] for mask in range(256)], dtype=np.int64)
    table = scenario_ranks(*fabric.arguments(), states)
    scenarios = queue_scenarios(table, states.sum(axis=1), design['traffic_direction'], calibrated, full)
    tasks = [(scenario, design['seed_base'] + index) for scenario in scenarios for index in range(settings['seeds'])]
    run = partial(queue_trial, args=static_arguments(fabric), direction=design['traffic_direction'],
                  frames=settings['queue_frames'], warmup=settings['queue_warmup'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = [row for group in pool.map(run, tasks) for row in group]
    return result


def circuit_trial(task, records, scenarios, arguments, mixes):
    label, seed = task
    group, probability, width, obstruction, reserve, stages = scenarios[label]
    fabric, args = arguments[width]
    random = np.random.default_rng(np.random.SeedSequence([seed, 2111]))
    names = list(random.permutation(mixes[group]))
    offsets = random.integers(0, 12, size=len(names), dtype=np.int64)
    layers, lengths = circuit_mix(records, names)
    standalone = np.asarray([sum(max(1, value) for value in records[name]['layers']) for name in names])
    deadline = int(np.max(offsets + standalone))
    horizon = int(np.ceil(4 * (max(standalone) + 150) / probability))
    supply = supply_trace(horizon, len(fabric.factory_tiles), seed, probability, two_stage=stages)
    blockade = np.zeros((8, len(fabric.tiles)), dtype=np.uint8)
    if obstruction:
        blockade[:2, list(fabric.tiles).index(fabric.bridge_tiles[0])] = 1
    rows = []
    expected = sum(records[name]['t_count'] for name in names)
    for policy, title in enumerate(POLICIES):
        finish, stalls, served = circuit_run(*args, layers, lengths, offsets, supply, blockade, policy, reserve)
        assert served == expected and np.all(finish - offsets == standalone + stalls)
        rows.append(dict(name=label, seed=seed, policy=title, benchmarks=names, offsets=offsets.tolist(),
                         probability=probability, width=width, block_epochs=2 if obstruction else 0,
                         reserve=reserve, two_stage=stages, families=group, delivered=served,
                         makespan=int(finish.max()), ideal_local_port_makespan=deadline,
                         per_program_finish=finish.tolist(), idle_port_epochs=int(stalls.sum()),
                         mean_slowdown=float(np.mean((finish - offsets) / standalone)),
                         memory_exposure_at_1e_4=float(-np.expm1(stalls.sum() * np.log1p(-.0001)))))
    return rows


def run_circuits(full, design, records, workers):
    settings = design['full' if full else 'smoke']
    scenarios = {'generated': ('generated', .5, 1, False, 0, False), 'public': ('public', .5, 1, False, 0, False),
                 'public_wide': ('public', .5, 2, False, 0, False), 'public_blocked': ('public', .5, 1, True, 0, False),
                 'public_buffered': ('public', .5, 1, False, 2, False), 'public_two_stage': ('public', .5, 1, False, 0, True),
                 'public_rare': ('public', .10, 1, False, 0, False)}
    if not full:
        scenarios = {key: scenarios[key] for key in ('generated', 'public', 'public_blocked', 'public_two_stage')}
    fabrics = {width: bank_fabric(bridges=width) for width in {item[2] for item in scenarios.values()}}
    arguments = {width: (fabric, static_arguments(fabric)) for width, fabric in fabrics.items()}
    tasks = [(label, design['seed_base'] + index) for label in scenarios for index in range(settings['seeds'])]
    run = partial(circuit_trial, records=records, scenarios=scenarios, arguments=arguments, mixes=mixtures(records))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [row for group in pool.map(run, tasks) for row in group]
