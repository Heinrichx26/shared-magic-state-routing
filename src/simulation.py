from collections import deque
from functools import lru_cache

import numpy as np
from numba import njit

from routing import route


POLICIES = ('queue_weight', 'oldest', 'greedy', 'round_robin', 'static_partition', 'bank_partition', 'critical_path')


def fixed_routes(fabric):
    by_tile = {tile: index for index, tile in enumerate(fabric.tiles)}
    options = []
    for target in fabric.program_tiles:
        previous = {target: None}
        agenda = deque([target])
        while agenda:
            column, row = agenda.popleft()
            for tile in ((column - 1, row), (column, row - 1), (column + 1, row), (column, row + 1)):
                if tile in by_tile and tile not in previous:
                    previous[tile] = (column, row)
                    agenda.append(tile)
        choices = []
        for source in fabric.factory_tiles:
            chain = []
            if source in previous:
                current = source
                while current is not None:
                    chain.append(by_tile[current])
                    current = previous[current]
            choices.append(chain)
        options.append(choices)

    @lru_cache(maxsize=None)
    def assignment(program, used):
        if program == len(options):
            return 0, ()
        candidates = []
        for port, chain in enumerate(options[program]):
            if used & (1 << port) or not chain:
                continue
            cost, rest = assignment(program + 1, used | (1 << port))
            candidates.append((len(chain) + cost, (port,) + rest))
        cost, rest = assignment(program + 1, used)
        candidates.append((10000 + cost, (-1,) + rest))
        return min(candidates)

    _, owners = assignment(0, 0)
    paths = np.zeros((len(owners), len(fabric.tiles)), dtype=np.uint8)
    for program, owner in enumerate(owners):
        if owner >= 0:
            paths[program, options[program][owner]] = 1
    return np.array(owners, dtype=np.int64), paths


def static_arguments(fabric):
    barrier = np.array([tile in fabric.bridge_tiles for tile in fabric.tiles], dtype=np.uint8)
    return (*fabric.arguments(), barrier, *fixed_routes(fabric))


@njit(cache=True, nogil=True)
def dispatch(first, following, head, capacity, source_arcs, tile_arcs, terminals,
             barrier, owners, static_paths, present, queue, age, priority, frame, policy):
    ready = (present > 0).astype(np.int64)
    if policy == 4:
        selected = np.zeros(len(queue), dtype=np.uint8)
        consumed = np.zeros(len(present), dtype=np.int64)
        held = np.zeros(len(tile_arcs), dtype=np.uint8)
        unavailable = (capacity[tile_arcs] == 0).astype(np.uint8)
        for program in np.argsort(-age, kind='mergesort'):
            owner = owners[program]
            if queue[program] > 0 and owner >= 0 and ready[owner] and not np.any((held | unavailable) & static_paths[program]):
                selected[program] = 1
                consumed[owner] = 1
                held |= static_paths[program]
        return selected, consumed
    weights = queue * (len(queue) + 1) + (np.arange(len(queue)) + frame) % len(queue)
    weights = np.where(queue > 0, weights, 0)
    if policy == 1:
        weights = np.where(queue > 0, age * (len(queue) + 1) + (np.arange(len(queue)) + frame) % len(queue), 0)
    if policy == 3:
        weights = np.where(queue > 0, 1 + (np.arange(len(queue)) + frame) % len(queue), 0)
    if policy == 6:
        weights = np.where(queue > 0, priority * 1024 + np.minimum(age, 1023), 0)
    closed = barrier if policy == 5 else np.zeros(len(tile_arcs), dtype=np.uint8)
    selected, remaining = route(first, following, head, capacity, source_arcs, tile_arcs, terminals,
                                ready, weights, policy != 2, closed)
    return selected, remaining[source_arcs ^ 1]


def supply_trace(frames, factories, seed, probability=.5, common=0., duration=(1, 1), two_stage=False):
    random = np.random.default_rng(np.random.SeedSequence([seed, 713]))
    successes = random.random((frames, factories)) < probability
    if common:
        shared = random.random(frames) < common
        successes[shared] = (random.random(shared.sum()) < probability)[:, None]
    if two_stage:
        output = np.zeros_like(successes)
        inspect = random.random((frames, factories)) < np.sqrt(probability)
        accept = random.random((frames, factories)) < np.sqrt(probability)
        for factory in range(factories):
            time = 0
            while time < frames:
                time += duration[0]
                if time > frames or not inspect[time - 1, factory]:
                    continue
                time += duration[1]
                if time <= frames and accept[time - 1, factory]:
                    output[time - 1, factory] = True
        return output.astype(np.uint8)
    return successes.astype(np.uint8)


def arrival_trace(frames, rates, seed, burst=False):
    random = np.random.default_rng(np.random.SeedSequence([seed, 1109]))
    if burst:
        state = random.random() < .5
        multipliers = np.empty(frames)
        for frame in range(frames):
            if random.random() < .05:
                state = not state
            multipliers[frame] = 1.45 if state else .55
        probabilities = np.asarray(rates)[None, :] * multipliers[:, None]
        if np.any(probabilities > 1):
            raise ValueError('Burst model requires valid marginal probabilities.')
    else:
        probabilities = np.asarray(rates)
    return (random.random((frames, len(rates))) < probabilities).astype(np.uint8)


@njit(cache=True, nogil=True)
def queue_run(first, following, head, capacity, source_arcs, tile_arcs, terminals, barrier, owners, static_paths,
              arrivals, supply, warmup, policy, buffer_slots):
    frames, tenants = arrivals.shape
    queue = np.zeros(tenants, dtype=np.int64)
    seen = np.zeros(tenants, dtype=np.int64)
    served = np.zeros(tenants, dtype=np.int64)
    after = np.zeros(tenants, dtype=np.int64)
    timestamps = np.empty((tenants, frames), dtype=np.int32)
    present = np.zeros(len(source_arcs), dtype=np.int64)
    waits = np.zeros(frames + 1, dtype=np.int64)
    total_queue, idle, offered, overflow, consumed, occupancy = 0, 0, 0, 0, 0, 0
    exposure = np.zeros(frames, dtype=np.int64)
    cumulative = np.zeros((2, tenants), dtype=np.int64)
    for frame in range(frames):
        if frame == warmup:
            cumulative[0] = queue.copy()
        present += supply[frame]
        offered += int(supply[frame].sum())
        ages = np.zeros(tenants, dtype=np.int64)
        for program in range(tenants):
            if arrivals[frame, program]:
                timestamps[program, seen[program]] = frame
                seen[program] += 1
                queue[program] += 1
            if queue[program]:
                ages[program] = 1 + frame - timestamps[program, served[program]]
        take, used = dispatch(first, following, head, capacity, source_arcs, tile_arcs, terminals, barrier,
                              owners, static_paths, present, queue, ages, ages, frame, policy)
        present -= used
        consumed += int(used.sum())
        if frame >= warmup:
            after += take
            total_queue += queue.sum() - int(take.sum())
            idle += ((queue > 0) & (take == 0)).sum()
            for program in range(tenants):
                if take[program]:
                    waits[ages[program] - 1] += 1
        served += take
        queue -= take
        exposure[frame] = queue.sum()
        overflow += np.maximum(present - buffer_slots, 0).sum()
        present = np.minimum(present, buffer_slots)
        if frame >= warmup:
            occupancy += present.sum()
    cumulative[1] = queue
    assert np.array_equal(queue, seen - served)
    assert consumed == served.sum() and offered == consumed + overflow + present.sum()
    return after, total_queue, idle, waits, cumulative, exposure, occupancy, overflow, offered


def queue_metrics(raw, arrivals, warmup):
    after, queue, idle, hist, endpoints, path, occupancy, overflow, offered = raw
    observed = len(arrivals) - warmup
    cumulative = np.cumsum(hist)
    p95 = int(np.searchsorted(cumulative, int(np.ceil(.95 * cumulative[-1])))) if cumulative[-1] else None
    input_rate = arrivals[warmup:].sum(axis=0) / observed
    output_rate = after / observed
    return dict(throughput=float(output_rate.sum()), mean_queue=queue / observed, p95_wait_completed=p95,
                idle_port_epochs_per_frame=idle / observed, end_queue=int(endpoints[1].sum()),
                backlog_growth=float((endpoints[1] - endpoints[0]).sum() / observed),
                mean_reserve=occupancy / observed, discard_share=overflow / max(offered, 1),
                per_program_throughput=output_rate.tolist(), per_program_input=input_rate.tolist(),
                backlog_blocks=[round(float(block.mean()), 6) for block in np.array_split(path[warmup:], 12)])


@njit(cache=True, nogil=True)
def circuit_run(first, following, head, capacity, source_arcs, tile_arcs, terminals, barrier, owners, static_paths,
                layers, lengths, offsets, supply, blockades, policy, buffer_slots):
    tenants = len(lengths)
    stage = np.zeros(tenants, dtype=np.int64)
    need = layers[:, 0].copy()
    critical = np.zeros_like(layers)
    for program in range(tenants):
        for layer in range(lengths[program] - 1, -1, -1):
            critical[program, layer] = max(1, layers[program, layer]) + critical[program, layer + 1]
    finish = np.zeros(tenants, dtype=np.int64)
    stalls = np.zeros(tenants, dtype=np.int64)
    ages = np.zeros(tenants, dtype=np.int64)
    present = np.zeros(len(source_arcs), dtype=np.int64)
    served = 0
    for frame in range(len(supply)):
        active = (offsets <= frame) & (stage < lengths)
        waiting = np.where(active, need, 0)
        ages = np.where(waiting > 0, ages + 1, 0)
        priorities = np.zeros(tenants, dtype=np.int64)
        for program in range(tenants):
            if active[program]:
                priorities[program] = critical[program, stage[program] + 1] + max(1, need[program])
        present += supply[frame]
        physical = capacity.copy()
        for index, blocked in enumerate(blockades[frame % len(blockades)]):
            if blocked:
                physical[tile_arcs[index]] = 0
        take, used = dispatch(first, following, head, physical, source_arcs, tile_arcs, terminals, barrier,
                              owners, static_paths, present, waiting, ages, priorities, frame, policy)
        assert take.sum() == used.sum()
        present = np.minimum(present - used, buffer_slots)
        stalls += (waiting > 0) & (take == 0)
        need -= take
        served += int(take.sum())
        ages = np.where(take > 0, 0, ages)
        for program in range(tenants):
            if active[program] and need[program] == 0:
                stage[program] += 1
                if stage[program] == lengths[program]:
                    finish[program] = frame + 1
                else:
                    need[program] = layers[program, stage[program]]
        if finish.min() > 0:
            assert served == layers.sum()
            return finish, stalls, served
    raise RuntimeError('Increase the recorded supply horizon to complete the circuit mix.')
