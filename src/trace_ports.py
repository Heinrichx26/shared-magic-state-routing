"""Audit finite-trace delivery to two specified Z edges with ongoing operations reserved."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from bank_transport import transport
from routing import GraphBuilder
from telemetry_study import ROOT, linkage_table


PATTERNS = np.array(list(product((0, 1), repeat=4)), dtype=np.int64)


def topology(text):
    kinds, labels, neighbors, starts = {}, {}, {}, {}
    carried = defaultdict(set)
    for line in text.splitlines():
        fields = line.split()
        if fields[0] == 'node':
            node = int(fields[1])
            kinds[node], labels[fields[3]] = fields[2], node
        elif fields[0] == 'adj':
            neighbors[int(fields[1])] = set(map(int, fields[2].split(',')))
        elif fields[0] == 's':
            cycle, operation = int(fields[1]), int(fields[2])
            first = starts.setdefault(operation, cycle)
            if cycle > first and fields[7] != '-':
                carried[cycle].update(map(int, fields[7].split(',')))
    assert all(node in neighbors[other] for node in neighbors for other in neighbors[node])
    return kinds, labels, neighbors, carried


def port_network(nodes, labels, adjacency, monitored, qubits, blocked, shared):
    sources = set(monitored)
    allowed = {node for node, kind in nodes.items() if kind == 'B' or kind == 'M' and (shared or node in sources)}
    tiles = tuple(sorted(allowed - blocked))
    indices = {node: 1+2*index for index, node in enumerate(tiles)}
    terminals = np.arange(2*len(tiles)+1, 2*len(tiles)+1+len(qubits), dtype=np.int32)
    builder = GraphBuilder(int(terminals[-1])+1+len(monitored))
    tile_arcs = np.array([builder.add(indices[node], indices[node]+1) for node in tiles], dtype=np.int32)
    for node in tiles:
        for other in sorted(adjacency[node] & indices.keys()):
            if other not in sources:
                builder.add(indices[node]+1, indices[other])
    for qubit, terminal in zip(qubits, terminals):
        target = labels[f'd{qubit}Z']
        targets_pair = labels[f'd{qubit^1}Z']
        if {target, labels[f'd{qubit}X']} & blocked:
            continue
        side = adjacency[target] - adjacency[targets_pair]
        assert len(side) == 1
        for node in side & indices.keys():
            if shared or nodes[node] == 'B':
                builder.add(indices[node]+1, int(terminal))
    source_arcs = np.array([builder.add(0, indices.get(node, int(terminals[-1])+1+index))
                            for index, node in enumerate(monitored)], dtype=np.int32)
    return builder.build(), source_arcs, tile_arcs, terminals


def cost_table(nodes, labels, adjacency, monitored, qubits, blocked, shared, reference):
    graph, source_arcs, tile_arcs, terminals = port_network(nodes, labels, adjacency, monitored, qubits, blocked, shared)
    ranks = linkage_table(graph.first, graph.following, graph.head, graph.capacity, source_arcs,
                          tile_arcs, terminals, PATTERNS)
    if reference:
        import networkx as nx
        for state_index, state in enumerate(PATTERNS):
            for mask in (1, 2, 3):
                reference_graph = nx.DiGraph()
                reference_graph.add_nodes_from([0, 'sink'])
                for edge_index, (tail, head, capacity) in enumerate(graph.links):
                    enabled = tail != 0 or state[list(source_arcs).index(2*edge_index)]
                    reference_graph.add_edge(tail, head, capacity=capacity*enabled)
                for index, terminal in enumerate(terminals):
                    reference_graph.add_edge(int(terminal), 'sink', capacity=int(mask >> index & 1))
                assert nx.maximum_flow_value(reference_graph, 0, 'sink') == ranks[mask, state_index]
    return tuple(ranks[3].tolist())


def outcomes(cost, counts):
    ranks = np.asarray(cost, dtype=np.int64)
    marginals = counts @ PATTERNS
    marginal = 0
    previous = 0
    for level in sorted(set(marginals) - {0}):
        index = int((marginals >= level) @ np.array([8, 4, 2, 1]))
        marginal += (level - previous) * ranks[index]
        previous = level
    joint = counts.reshape(4, 4)
    bank, *_ = transport(ranks.reshape(4, 4), joint.sum(axis=1), joint.sum(axis=0))
    observed = int(counts @ ranks)
    assert marginal <= bank <= observed
    return list(map(int, [marginal, bank, observed]))


def study(scale):
    directory = ROOT/'results/assessment'/scale
    if scale == 'full':
        assert json.loads((directory.parent/'smoke/trace_ports.json').read_bytes())['complete']
    results = []
    verification = 0
    for source, traces in [('puremagic', 'puremagic_traces'), ('public_arithmetic', 'arithmetic_traces')]:
        study_data = json.loads((directory/(source+'.json')).read_bytes())
        assert study_data['complete']
        width = {row['circuit']: row['qubits'] for row in study_data.get('inputs', [])}
        width.update({'tiny': 4, 'small_4q': 4, 'mixed_8q': 8})
        for run in study_data['rows']:
            name, mode = run['fixture'], run['mode']
            stem = f'{name}_{mode}_{run["seed"]}'
            def read(suffix):
                return gzip.decompress((directory/traces/(stem+'.'+suffix+'.gz')).read_bytes()).decode()
            nodes, labels, adjacency, carried = topology(read('trace'))
            positions = [run['all_ids'].index(node) for node in run['monitored_ids']]
            targets = [0, width[name]-1]
            profiles, by_signature = {}, defaultdict(Counter)
            for cycle, bits in enumerate(read('ready').splitlines(), 1):
                mask = frozenset(carried.get(cycle, ()))
                if mask not in profiles:
                    oracle = not profiles and run['seed'] in (17, 29)
                    profiles[mask] = cost_table(nodes, labels, adjacency, run['monitored_ids'], targets, mask,
                                                mode == 'shared', oracle)
                    verification += int(oracle)*48
                state = int(''.join(bits[index] for index in positions), 2)
                by_signature[profiles[mask]][state] += 1
            strata = []
            for costs, state_counts in sorted(by_signature.items()):
                counts = np.array([state_counts[index] for index in range(16)], dtype=np.int64)
                strata.append(dict(ranks=costs, counts=counts.tolist(), limits=outcomes(costs, counts)))
            scores = np.sum([row['limits'] for row in strata], axis=0).tolist()
            assert sum(sum(row['counts']) for row in strata) == run['cycles']
            results.append(dict(source=source, circuit=name, mode=mode, seed=run['seed'], targets=targets,
                                monitored_ids=run['monitored_ids'], cycles=run['cycles'], limits=scores, strata=strata))
    result = dict(complete=True, networkx_checks=verification, rows=results)
    (directory/'trace_ports.json').write_text(json.dumps(result, separators=(',', ':'))+'\n', encoding='utf-8')
    print(scale, len(results), 'schedules', np.sum([row['limits'] for row in results], axis=0).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    study(parser.parse_args().scale)
