"""Train recording pairs from rotating pair histograms, retaining no joint snapshots."""

import argparse
import gzip
import json
from collections import Counter, defaultdict

import numpy as np

from frozen_replay import digest
from recording_choice import as_masks, geometric_distance, optimum, pairings, port_network, rank_two_flats, topology
from routing import route
from telemetry_study import ROOT


def rounds(outputs=8):
    ring = list(range(outputs))
    result = []
    for _ in range(outputs - 1):
        result.append(tuple((ring[index], ring[-1-index]) for index in range(outputs//2)))
        ring = [ring[0], ring[-1], *ring[1:-1]]
    assert len({tuple(sorted(pair)) for matching in result for pair in matching}) == outputs * (outputs-1)//2
    return result


def geometry(nodes, labels, adjacency, sources, ports, blocked, shared):
    graph, arcs, tiles, terminals = port_network(nodes, labels, adjacency, sources, ports, blocked, shared)
    def rank(mask):
        bits = np.array([int(mask >> index & 1) for index in range(len(sources))], dtype=np.int64)
        chosen, _ = route(graph.first, graph.following, graph.head, graph.capacity, arcs, tiles, terminals, bits,
                          np.ones(len(ports), dtype=np.int64))
        return int(chosen.sum())
    return rank_two_flats(rank, len(sources))


def collect(directory, case, inputs, salt):
    schedule = rounds()
    random = np.random.default_rng(380363 + salt)
    pending, saved = {}, defaultdict(lambda: defaultdict(Counter))
    complete_blocks, cycles = Counter(), 0
    for row in case['rows']:
        if row['split'] != 'calibration':
            continue
        stem = f"{case['circuit']}_{case['mode']}_{row['seed']}"
        source = inputs[case['circuit'],case['mode'],row['seed']]
        indices = [source['all_ids'].index(node) for node in case['outputs']]
        trace, = directory.glob('*/'+stem+'.trace.gz')
        nodes, labels, adjacency, occupied = topology(gzip.decompress(trace.read_bytes()).decode())
        geometries = {}
        with gzip.open(trace.with_name(stem+'.ready.gz'), 'rt', encoding='ascii') as stream:
            for cycle, line in enumerate(stream, 1):
                blocked = frozenset(occupied.get(cycle, ()))
                if blocked not in geometries:
                    geometries[blocked] = geometry(nodes, labels, adjacency, case['outputs'], case['qubits'], blocked, case['mode']=='shared')
                flats = geometries[blocked]
                if flats not in pending:
                    pending[flats] = [random.permutation(len(schedule)).tolist(), defaultdict(Counter)]
                order, counters = pending[flats]
                for first, second in schedule[order.pop()]:
                    bank = (1<<first) | (1<<second)
                    pattern = (int(line[indices[first]]) << first) | (int(line[indices[second]]) << second)
                    counters[bank][pattern] += 1
                if not order:
                    for bank, frequencies in counters.items():
                        saved[flats][bank].update(frequencies)
                    complete_blocks[flats] += 1
                    del pending[flats]
                cycles += 1
    assert cycles == sum(row['cycles'] for row in case['rows'] if row['split']=='calibration')
    profiles = [(flats, {bank:tuple(sorted(frequencies.items())) for bank, frequencies in counters.items()})
                for flats,counters in saved.items()]
    assert all(len(counts) == 28 and {sum(v for _,v in hist) for hist in counts.values()} == {complete_blocks[flats]}
               for flats,counts in profiles)
    return profiles, cycles, 7*sum(complete_blocks.values())


def learn(scale):
    directory = ROOT/'results/assessment'/scale
    if scale == 'full':
        assert json.loads((directory.parent/'smoke/partial_calibration.json').read_bytes())['complete']
    full = directory.parent/'full'
    inputs = {(row['fixture'],row['mode'],row['seed']):row for name in ('puremagic','public_arithmetic')
              for row in json.loads((full/(name+'.json')).read_bytes())['rows']}
    cases = sorted(json.loads((full/'recording_choice.json').read_bytes())['cases'], key=lambda case:(case['circuit'],case['mode']))
    rows = []
    for index,case in enumerate(cases):
        if scale=='smoke' and case['circuit'] != 'mixed_8q':
            continue
        profiles, cycles, used = collect(full, case, inputs, index)
        candidates = sorted(pairings(tuple(range(8))))
        scores = [sum(optimum(flats,tuple(counts[bank] for bank in as_masks(pairs))) for flats,counts in profiles)
                  for pairs in candidates]
        distances = [geometric_distance(pairs,case['coordinates']) for pairs in candidates]
        listed = candidates[0]
        best = lambda choices: min(choices, key=lambda idx:(-scores[idx],distances[idx],candidates[idx]))
        chosen = {key:candidates[best([idx for idx,length in enumerate(distances) if length <= cap])]
                  for key,cap in [('rotating',max(distances)),('rotating_list',geometric_distance(listed,case['coordinates'])),
                                  ('rotating_short',min(distances))]}
        rows.append(dict(circuit=case['circuit'],mode=case['mode'],cycles=cycles,used=used, round_seed=380363+index,
                         calibration_seeds=[r['seed'] for r in case['rows'] if r['split']=='calibration'],policies=chosen,
                         counts=[dict(flats=flats,histograms=counts) for flats,counts in profiles],scores=list(map(str,scores))))
    policies = {case['circuit']+':'+case['mode']:case['policies'] for case in rows}
    output = dict(complete=True, cases=rows, policy_hash=digest(policies), cycles=sum(r['cycles'] for r in rows),
                  used=sum(r['used'] for r in rows))
    (directory/'partial_calibration.json').write_text(json.dumps(output,separators=(',', ':'))+'\n',encoding='utf-8')
    print(scale,'rotating-pair calibration',len(rows),'settings',output['used'],'of',output['cycles'],'cycles',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=['smoke','full'])
    learn(parser.parse_args().scale)
