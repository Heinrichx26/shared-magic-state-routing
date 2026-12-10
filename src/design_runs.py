from fractions import Fraction
from math import comb
from time import perf_counter

import numpy as np

from capacity import (boundary_from_ranks, cut_boundary, independent_supply, rank_sums, two_bank_upper)
from routing import bank_fabric, grid_fabric, route_counted
from simulation import supply_trace
from streaming import estimate_capacity


def capacity_grid(full, design):
    records, profiles = [], {}
    widths = design['full' if full else 'smoke']['widths']
    common_grid = [Fraction(0), Fraction(1, 4), Fraction(3, 4)] if full else [Fraction(0)]
    for width in widths:
        fabric = bank_fabric(bridges=width)
        states, uniform = independent_supply(8)
        independent = rank_sums(*fabric.arguments(), states, uniform)
        both = states[[0, -1]].copy()
        together = rank_sums(*fabric.arguments(), both, np.array([1, 1], dtype=np.int64))
        profiles[f'width_{width}'] = independent.tolist()
        for common in common_grid:
            states, masses = independent_supply(8, common=common)
            denom = 256 * common.denominator
            numerator = (common.denominator - common.numerator) * independent + 128 * common.numerator * together
            for right_weight in ([1, 2, 3, 5] if full else [1, 3]):
                direction = [1] * 4 + [right_weight] * 4
                oracle = boundary_from_ranks(numerator, denom, direction)
                bound = two_bank_upper(4, 6, 2, width, direction, common=common)
                assert oracle['scale'] <= bound
                cut = cut_boundary(fabric, states, masses, direction)
                assert cut['scale'] == oracle['scale']
                records.append(dict(width=width, right_weight=right_weight, common=float(common),
                                    exact=str(cut['scale']), multiplier=float(cut['scale']),
                                    throughput=float(cut['scale'] * sum(direction)),
                                    single_and_all=float(oracle['loose_scale']), aggregated_upper=float(bound),
                                    active_masks=oracle['masks'], cut_steps=len(cut['iterations']),
                                    cut_vertices=cut['vertices'], cut_arcs=cut['arcs']))
    return records, profiles


def conversion_increment(programs, left, right, crossings):
    numerator = 0
    for supply_left in range(left + 1):
        for supply_right in range(right + 1):
            if supply_right + min(supply_left, crossings - 1) < programs:
                weight = comb(left, supply_left) * comb(right, supply_right)
                numerator += weight * (1 - 2 * int(supply_left >= crossings))
    return Fraction(numerator, 2 ** (left + right + 1))


def floorplan_grid(full, design):
    records = []
    for added in range(4 if full else 2):
        for placement in ('edge', 'crossing', 'adjacent_open'):
            conversions = added if placement != 'edge' else 0
            fabric = bank_fabric(4, 6, 2 + added, 3, conversions, height=8)
            if placement == 'adjacent_open':
                original = bank_fabric(4, 6, 2, 3, height=8)
                fabric = grid_fabric(original.tiles, fabric.factory_tiles, fabric.program_tiles, fabric.banks, original.bridge_tiles)
                conversions = 0
            states, masses = independent_supply(8 + added)
            result = cut_boundary(fabric, states, masses, design['traffic_direction'])
            limit = two_bank_upper(4, 6, 2 + added, 3 - conversions, design['traffic_direction'])
            assert result['scale'] <= limit
            records.append(dict(placement=placement, added=added, factories=8 + added, width=3 - conversions,
                                footprint_columns=11, footprint_rows=8, routing_tiles=len(fabric.tiles),
                                factory_tiles=fabric.factory_tiles, program_tiles=fabric.program_tiles,
                                closed_tiles=fabric.disabled_tiles, exact=str(result['scale']),
                                witness=result['witness'], throughput=float(result['scale'] * 16),
                                aggregated_upper=float(limit * 16),
                                next_right_rank_change=str(conversion_increment(4, 6, 2 + added, 3 - conversions))
                                if 3 > conversions else None))
    return records


def timing_grid(full, design):
    records = []
    trials = design['full' if full else 'smoke']['timing_trials']
    random = np.random.default_rng(design['seed_base'] + 1523)
    for bank in ([4, 8, 16, 32] if full else [4, 8]):
        fabric = bank_fabric(bank, bank + 2, bank - 2, 1)
        for reuse in (False, True):
            route_counted(*fabric.arguments(), np.ones(2 * bank, dtype=np.int64), np.ones(2 * bank, dtype=np.int64), True, None, None, reuse)
        for kind in ('independent', 'left_only'):
            for trial in range(trials):
                ready = (random.random(2 * bank) < .5).astype(np.int64)
                if kind == 'left_only':
                    ready[:bank + 2] = 1
                    ready[bank + 2:] = 0
                weight = random.permutation(2 * bank).astype(np.int64) + 1
                if kind == 'left_only':
                    weight[bank:] += 2 * bank
                scans, times, choices = {}, {}, {}
                for reuse in ([False, True] if trial % 2 else [True, False]):
                    start = perf_counter()
                    chosen, _, scanned = route_counted(*fabric.arguments(), ready, weight, True, None, None, reuse)
                    times[reuse] = (perf_counter() - start) * 1e6
                    choices[reuse], scans[reuse] = chosen, scanned
                assert np.array_equal(choices[True], choices[False]) and scans[True] <= scans[False]
                records.append(dict(programs=2 * bank, scenario=kind, trial=trial, scans=scans[True],
                                    plain_scans=scans[False], microseconds=times[True], plain_us=times[False]))
    return records


def stream_grid(full, design):
    records = []
    for bank in ([4, 8, 16, 32] if full else [4, 8]):
        fabric = bank_fabric(bank, bank + 2, bank - 2, 2)
        direction = [1] * bank + [3] * bank
        bound = float(two_bank_upper(bank, bank + 2, bank - 2, 2, direction))
        samples = [2000, 10000, 30000] if full else [1200]
        repetitions = design['full' if full else 'smoke']['capacity_trials'] if bank == 4 else (3 if full else 1)
        for trial in range(repetitions):
            seed = design['seed_base'] + 3001 + trial
            largest = max(samples) if trial < 3 or bank > 4 else min(samples)
            supply = supply_trace(largest, 2 * bank, seed)
            for size in samples:
                if size > largest:
                    continue
                start = perf_counter()
                result = estimate_capacity(fabric, supply[:size], direction, upper_hint=bound)
                records.append(dict(programs=2 * bank, factories=2 * bank, seed=seed, **result,
                                    seconds=perf_counter() - start, analytical_upper=bound,
                                    combined_upper=min(bound, result['upper'])))
    return records
