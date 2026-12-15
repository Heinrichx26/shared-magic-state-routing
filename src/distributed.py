"""Replay one distributed circuit with two-link remote gates and one-link injections."""

import argparse
import json
import re

import numpy as np
from numba import njit

from analyse import summarize
from network import Hub, graph, independent
from replay import ROOT, OUT, MODES, priorities, stream


def compile_layers(path, mapping, modules=4):
    gates = []
    layers = []
    for record in path.read_text(encoding='utf-8').splitlines():
        name = record.split()[0]
        if name in ('include', 'creg', 'OPENQASM'):
            continue
        qubits = [int(label) for label in re.findall(r'q\[(\d+)\]', record)]
        if name == 'qreg':
            width = qubits[0]
            next_layer = [0] * width
            continue
        assert qubits and len(set(qubits)) == len(qubits)
        depth = max(next_layer[index] for index in qubits)
        if name == 'barrier':
            for index in qubits:
                next_layer[index] = depth
            continue
        assert name in ('t', 'tdg', 's', 'sdg', 'cx', 'x', 'h', 'measure')
        if depth == len(layers):
            layers.append([])
        for index in qubits:
            next_layer[index] = depth + 1
        ports = sorted({index % modules if mapping == 'cyclic' else modules * index // width for index in qubits})
        pair_mask = sum(1 << port for port in ports)
        code = pair_mask if len(ports) == 2 else -pair_mask if name in ('t','tdg') else 0
        gates.append((depth, tuple(qubits), code))
        layers[depth].append(code)
    previous = [-1] * width
    for depth, qubits, code in gates:
        for index in qubits:
            assert previous[index] < depth
            previous[index] = depth
    schedule = np.zeros((len(layers), max(map(len, layers))), dtype=np.int64 if modules >= 32 else np.int32)
    for level, values in enumerate(layers):
        schedule[level, :len(values)] = values
    return schedule, dict(gates=len(gates), layers=len(layers), remote=int((schedule > 0).sum()),
                          injections=int((schedule < 0).sum()), qubits=width)


@njit(cache=True)
def complete(schedule, rule, factories, links):
    epoch, old, injections, remote, pairs, contention = 0, 0, 0, 0, 0, 0
    for layer in schedule:
        pending = layer.copy()
        while True:
            if epoch >= len(links):
                raise RuntimeError('Insufficient supply')
            available = links[epoch]
            reserved, request = 0, 0
            for index in range(len(pending)):
                need = pending[index]
                if need > 0 and need & available == need:
                    assert reserved & need == 0
                    reserved |= need
                    available ^= need
                    pending[index] = 0
                    remote += 1
                elif need < 0:
                    request |= -need
            if reserved & request:
                contention += 1
            sent, old = rule[old, factories[epoch], request & available]
            assert sent & reserved == 0 and (sent | reserved) & links[epoch] == (sent | reserved)
            for port in range(4):
                pairs += ((sent | reserved) >> port) & 1
            for index in range(len(pending)):
                if pending[index] < 0 and (-pending[index]) & sent:
                    sent ^= -pending[index]
                    pending[index] = 0
                    injections += 1
            assert sent == 0
            epoch += 1
            if not np.any(pending):
                break
    return epoch, injections, remote, pairs, contention


def experiment(full):
    instances = json.loads((OUT / 'certificate_full.json').read_bytes())['cases']
    jobs, metadata = {}, {}
    for path in sorted((ROOT/'data/compiled_arithmetic').glob('*.cliffordt.qasm')):
        for mapping in ['block','cyclic']:
            key = path.stem.split('.')[0] + '_' + mapping
            jobs[key], metadata[key] = compile_layers(path, mapping)
    print('Circuit and remote gate counts', {label:row['remote'] for label,row in metadata.items()}, flush=True)
    observations = []
    models = ['independent','mixed','adverse','persistent']
    for number, row in enumerate(instances):
        if row['width'] != 4 or row['seed'] > 1 or (not full and number != 45):
            continue
        hub = Hub(graph(4, row['topology']), *[independent(probs) for probs in row['probs']])
        rules = priorities(hub, np.array(row['bias']))
        for model_id, model in enumerate(models):
            times = {key:[] for key in jobs}
            conflicts = {key:[] for key in jobs}
            for replicate in range(48 if full else 3):
                source, ready = stream(hub, [54761,number,model_id,replicate],model,30000)
                for key, schedule in jobs.items():
                    record = metadata[key]
                    results = [complete(schedule, rule, source, ready) for rule in rules]
                    for duration, count, remote, pairs, contention in results:
                        assert duration >= record['layers'] and count == record['injections']
                        assert remote == record['remote'] and pairs == 2 * remote + count
                    times[key].append([entry[0] for entry in results])
                    conflicts[key].append([entry[4] for entry in results])
            observations.extend(dict(number=number, model=model, circuit=key, observations=times[key],
                                     conflict_slots=conflicts[key]) for key in jobs)
    rng = np.random.default_rng(41801)
    aggregate = {}
    for model in models:
        cells = [row for row in observations if row['model'] == model]
        summary = summarize(cells, rng, 3000 if full else 100)
        summary['conflicts'] = np.mean([np.mean(row['conflict_slots'],axis=0) for row in cells],axis=0).tolist()
        aggregate[model] = summary
        print(model, 'reductions', np.round(summary['reduction'],5), '95%', np.round(summary['interval'][0],4),
              'conflicts', round(summary['conflicts'][-1],3),flush=True)
    return dict(verified=True,methods=MODES,circuits=metadata,records=observations,aggregate=aggregate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'distributed_smoke.json').read_bytes())['verified']
    report = experiment(mode == 'full')
    (OUT / f'distributed_{mode}.json').write_text(json.dumps(report,separators=(',',':')),encoding='utf-8')
