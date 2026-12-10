"""Select equal-size recording partitions on independent PureMagic runs."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from time import perf_counter

import networkx as nx
import numpy as np
from scipy.optimize import linprog

from flat_capacity import certified_minimum, compress_banks, flat_rank, rank_two_flats
from routing import route
from telemetry_study import ROOT
from trace_ports import port_network, topology


WIDTHS = {'tiny': 4, 'small_4q': 4, 'mixed_8q': 8}


def pairings(outputs):
    if not outputs:
        yield ()
        return
    first, *others = outputs
    for index, second in enumerate(others):
        for suffix in pairings(others[:index] + others[index + 1:]):
            yield ((first, second), *suffix)


def independent_rank(graph, source_arcs, terminals, ready):
    reference = nx.DiGraph()
    reference.add_nodes_from(range(graph.size + 1))
    source_positions = {int(arc // 2): index for index, arc in enumerate(source_arcs)}
    for index, (tail, head, capacity) in enumerate(graph.links):
        reference.add_edge(tail, head, capacity=int(ready >> source_positions[index] & 1) if index in source_positions else capacity)
    for node in terminals:
        reference.add_edge(int(node), graph.size, capacity=1)
    return nx.maximum_flow_value(reference, 0, graph.size)


def trace_profiles(directory, trace_name, row, qubits, outputs, audit):
    stem = f'{row["fixture"]}_{row["mode"]}_{row["seed"]}'

    def read(suffix):
        return gzip.decompress((directory / trace_name / (stem + '.' + suffix + '.gz')).read_bytes()).decode()

    nodes, labels, adjacent, occupied = topology(read('trace'))
    assert len(row['all_ids']) >= outputs
    positions = [(2 * index + 1) * len(row['all_ids']) // (2 * outputs) for index in range(outputs)]
    monitored = [row['all_ids'][index] for index in positions]
    profiles, strata, checks = {}, defaultdict(Counter), 0
    for cycle, bits in enumerate(read('ready').splitlines(), 1):
        blocked = frozenset(occupied.get(cycle, ()))
        if blocked not in profiles:
            args = port_network(nodes, labels, adjacent, monitored, qubits, blocked, row['mode'] == 'shared')
            graph, source_arcs, tile_arcs, terminals = args

            @lru_cache(maxsize=None)
            def rank(mask):
                states = np.array([(mask >> index) & 1 for index in range(outputs)], dtype=np.int64)
                selection, _ = route(graph.first, graph.following, graph.head, graph.capacity, source_arcs,
                                     tile_arcs, terminals, states, np.ones(len(qubits), dtype=np.int64))
                return int(selection.sum())

            flats = rank_two_flats(rank, outputs)
            assert rank.cache_info().misses <= 1 + outputs * (outputs + 1) // 2
            if audit and not profiles:
                for mask in range(1 << outputs):
                    assert flat_rank(flats, mask) == independent_rank(graph, source_arcs, terminals, mask)
                    checks += 1
            profiles[blocked] = flats
        ready = sum(int(bits[position]) << index for index, position in enumerate(positions))
        strata[profiles[blocked]][ready] += 1
    assert sum(sum(counts.values()) for counts in strata.values()) == row['cycles']
    coordinates = {node: tuple(map(int, label[1:].split('-'))) for label, node in labels.items() if node in monitored}
    return dict(seed=row['seed'], outputs=monitored, coordinates=[coordinates[node] for node in monitored],
                cycles=row['cycles'], strata=list(strata.items()), flow_checks=checks)


def dense_minimum(flats, records):
    patterns = [tuple(mask for mask, _ in bank) for bank in records]
    joint_patterns = list(product(*[range(len(items)) for items in patterns]))
    offsets = np.cumsum([0, *(len(items) for items in patterns)])
    equalities = np.zeros((offsets[-1], len(joint_patterns)))
    costs = []
    for column, joint in enumerate(joint_patterns):
        equalities[np.asarray(joint) + offsets[:-1], column] = 1
        costs.append(flat_rank(flats, sum(items[index] for items, index in zip(patterns, joint))))
    rhs = [count for bank in records for _, count in bank]
    result = linprog(costs, A_eq=equalities, b_eq=rhs, bounds=(0, None), method='highs')
    assert result.success
    return result.fun


@lru_cache(maxsize=32768)
def optimum(flats, records):
    return certified_minimum(flats, records)


def guarantee(profiles, banks):
    return sum((optimum(flats, compress_banks(counts, banks)) for flats, counts in profiles['strata']), Fraction())


def score_candidates(traces, candidates, partitions):
    return [sum(guarantee(profile, partitions[pairs]) for profile in traces) for pairs in candidates]


def as_masks(pairs):
    return tuple(sum(1 << output for output in pair) for pair in pairs)


def geometric_distance(pairs, coordinates):
    return sum(sum(abs(a - b) for a, b in zip(coordinates[left], coordinates[right])) for left, right in pairs)


def analyze(directory, traces, name, circuit, mode, width, outputs):
    training_count = len(traces) // 2
    profiles = [trace_profiles(directory, name, row, (0, width - 1), outputs, audit=index == 0)
                for index, row in enumerate(traces)]
    assert all(profile['outputs'] == profiles[0]['outputs'] and profile['coordinates'] == profiles[0]['coordinates']
               for profile in profiles)
    candidates = sorted(pairings(tuple(range(outputs))))
    partitions = {candidate: as_masks(candidate) for candidate in candidates}
    coordinates = profiles[0]['coordinates']
    distance = {pairs: geometric_distance(pairs, coordinates) for pairs in candidates}
    nearest = min(candidates, key=lambda pairs: (distance[pairs], pairs))
    listed = candidates[0]
    scores = score_candidates(profiles[:training_count], candidates, partitions)
    index, _ = min(enumerate(candidates), key=lambda item: (-scores[item[0]], distance[item[1]], item[1]))
    selected = candidates[index]
    dense_checks = 0
    singleton_banks = tuple(1 << index for index in range(outputs))
    rows = []
    for index, profile in enumerate(profiles):
        synchronized = sum(sum(count * flat_rank(flats, ready) for ready, count in counts.items())
                           for flats, counts in profile['strata'])
        marginal = guarantee(profile, singleton_banks)
        estimates = {label: guarantee(profile, partitions[pairs])
                     for label, pairs in [('listed', listed), ('nearest', nearest), ('selected', selected)]}
        assert all(marginal <= value <= synchronized for value in estimates.values())
        if index == 0 or index == training_count:
            for flats, counts in profile['strata']:
                for banks in (partitions[nearest], partitions[selected], singleton_banks):
                    marginals = compress_banks(counts, banks)
                    assert abs(float(optimum(flats, marginals)) - dense_minimum(flats, marginals)) < 1e-7
                    dense_checks += 1
        rows.append(dict(split='calibration' if index < training_count else 'evaluation', seed=profile['seed'],
                         cycles=profile['cycles'], strata=[dict(flats=flats, counts=sorted(counts.items()))
                                                        for flats, counts in profile['strata']],
                         synchronized=synchronized, individual=str(marginal),
                         **{label: str(value) for label, value in estimates.items()}))
    print(circuit, mode, 'held-out', {key: str(sum(Fraction(row[key]) for row in rows[training_count:]))
                                    for key in ('individual', 'listed', 'nearest', 'selected', 'synchronized')}, flush=True)
    return dict(circuit=circuit, mode=mode, qubits=[0, width-1], outputs=profiles[0]['outputs'], coordinates=coordinates,
                candidates=candidates, calibration_scores=list(map(str, scores)), selected=selected, nearest=nearest,
                listed=listed, flow_checks=sum(profile['flow_checks'] for profile in profiles), dense_checks=dense_checks,
                rows=rows)


def size_check(bank_counts):
    checks = []
    for banks in bank_counts:
        outputs = 2 * banks
        full = (1 << outputs) - 1
        flats = ((0, 0), *((1, 1 << index) for index in range(outputs)), (2, full))
        records = tuple(((0, 7), (1 << (2 * index), 5), (1 << (2 * index + 1), 5), (3 << (2 * index), 3))
                        for index in range(banks))
        start = perf_counter()
        bound, certificate = certified_minimum(flats, records, details=True)
        seconds = perf_counter() - start
        assert bound == 26
        if banks <= 4:
            assert abs(dense_minimum(flats, records) - float(bound)) < 1e-7
        checks.append(dict(banks=banks, outputs=outputs, joint_patterns=str(4**banks), variables=certificate['variables'],
                           constraints=certificate['constraints'], count=str(bound), denominator=20, seconds=seconds))
    return checks


def transfer(cases):
    for case in cases:
        peers = [other for other in cases if other['mode'] == case['mode'] and other['circuit'] != case['circuit']]
        if not peers:
            continue
        candidates = case['candidates']
        assert all(other['candidates'] == candidates for other in peers)
        lengths = [sum(row['cycles'] for row in other['rows'] if row['split'] == 'calibration') for other in peers]
        scores = [sum(Fraction(other['calibration_scores'][index]) / length for other, length in zip(peers, lengths))
                  for index in range(len(candidates))]
        best = min(range(len(candidates)), key=lambda index: (-scores[index], geometric_distance(candidates[index], case['coordinates']), candidates[index]))
        case['transfer'] = candidates[best]
        case['transfer_training'] = [other['circuit'] for other in peers]
        banks = as_masks(candidates[best])
        for row in case['rows']:
            if row['split'] == 'evaluation':
                row['transfer'] = str(sum(optimum(tuple(map(tuple, item['flats'])), compress_banks(dict(item['counts']), banks))
                                          for item in row['strata']))
                assert Fraction(row['individual']) <= Fraction(row['transfer']) <= row['synchronized']


def study(scale):
    full = scale == 'full'
    directory = ROOT / 'results' / 'assessment' / scale
    if full:
        assert json.loads((directory.parent / 'smoke' / 'recording_choice.json').read_bytes())['complete']
    traced = ROOT / 'results' / 'assessment' / 'full'
    result = dict(complete=True, scaling=size_check((2, 4, 8, 16, 32) if full else (2, 4)), cases=[])
    for study_name, trace_name in [('puremagic', 'puremagic_traces'), ('public_arithmetic', 'arithmetic_traces')]:
        data = json.loads((traced / (study_name + '.json')).read_bytes())
        widths = WIDTHS | {row['circuit']: row['qubits'] for row in data.get('inputs', [])}
        settings = defaultdict(list)
        for row in data['rows']:
            settings[row['fixture'], row['mode']].append(row)
        for (circuit, mode), traces in sorted(settings.items()):
            if not full and (study_name != 'puremagic' or circuit not in ('tiny', 'small_4q')):
                continue
            ordered = sorted(traces, key=lambda row: row['seed'])
            result['cases'].append(analyze(traced, ordered if full else ordered[:2], trace_name, circuit, mode,
                                           widths[circuit], outputs=8))
    transfer(result['cases'])
    (directory / 'recording_choice.json').write_text(json.dumps(result, separators=(',', ':')) + '\n', encoding='utf-8')
    print(result['scaling'], optimum.cache_info(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=['smoke', 'full'])
    study(parser.parse_args().scale)
