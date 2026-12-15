"""Fixed placements on large public dependency graphs with simultaneous services."""

import argparse
from collections import Counter
from functools import lru_cache
import json

import numpy as np

from dependency import precedence, protected
from design import budget, reserve_curve, top, weights
from heldout import indicators
from public_inputs import DATA, NAMES
from replay import OUT


METHODS = ('central', 'degree', 'placement', 'priority', 'unrestricted', 'two', 'duration', 'singleton')


@lru_cache(None)
def graphs(ports, full):
    return {name+'_'+mapping:precedence(DATA/(name+'.cliffordt.qasm'), mapping, ports, False)[1]
            for name in (NAMES if full else ['adder_n64','multiplier_n45']) if int(name.split('_n')[1]) >= ports
            for mapping in ('block','cyclic')}


def samples(ports, rates, repeat, seed, size):
    random = np.random.default_rng(seed)
    digits = 1 << np.arange(ports, dtype=np.int64)
    fresh = random.random((size, ports), dtype=np.float32) < np.asarray(rates, dtype=np.float32)
    factory = ports-fresh.sum(axis=1, dtype=np.int32)
    clock = np.maximum.accumulate(np.arange(size)*(random.random(size) >= repeat))
    available = (fresh @ digits)[clock]
    surviving = np.cumsum(random.random((size, ports), dtype=np.float32) >= .05, axis=1, dtype=np.int16)
    intact = (random.random((size, ports), dtype=np.float32) < .95**2) @ digits
    return factory[clock], available, surviving, intact


def deployment(ports, repeat, trial, full):
    generator = np.random.default_rng([416237, ports, trial])
    rates = tuple(generator.permutation([.2, .8]*(ports//2)).tolist())
    curve = reserve_curve(ports, repeat, .05, rates=rates)
    count = budget(curve, (curve[0]+curve[-1])/2)
    capacity = ports-2*count
    assert 0 < count < ports//2
    workloads = graphs(ports, full)
    settings = {}
    for name, graph in workloads.items():
        analytic, degree, _ = indicators(graph, rates, repeat, .05, count)
        traffic = Counter(tuple(port for port in range(ports) if int(mask) >> port & 1)
                          for mask in graph[0] if mask > 0)
        single, shared, _ = weights(traffic, rates, repeat, .05)
        duration = np.zeros(ports)
        for edge, mass in traffic.items():
            first, second = edge
            duration[list(edge)] += mass*(1+(1/(rates[first]*rates[second])-1)/(1-repeat))
            single[list(edge)] += shared[edge]
        settings[name] = [(ports,0,0), (capacity,degree,0), (capacity,analytic,0),
                          (capacity,analytic,-2), (capacity,analytic,-1), (capacity,analytic,2),
                          (capacity,top(duration,count),0), (capacity,top(single,count),0)]
    durations = []
    for replicate in range(6 if full else 2):
        chunks = []
        chunk = 0
        inputs = None
        for name, graph in workloads.items():
            row = []
            for reserved, mask, allowance in settings[name]:
                while True:
                    if inputs is None:
                        chunks.append(samples(ports, rates, repeat, [18161,ports,trial,replicate,chunk], 32768))
                        chunk += 1
                        assert chunk <= 32
                        inputs = tuple(np.concatenate(parts) for parts in zip(*chunks)) if chunk > 1 else chunks[0]
                    entry = protected(*graph, reserved, mask, *inputs, allowance)
                    if entry[0] > 0:
                        break
                    inputs = None
                assert allowance < 0 or entry[1] <= allowance
                row.append(entry)
            durations.append(dict(name=name, replicate=replicate, values=row))
    return dict(ports=ports, repeat=repeat, trial=trial, rates=rates, count=count, settings=settings, raw=durations)


def summarize(rows, full):
    generator = np.random.default_rng(612513)
    comparisons = [(2,0), (2,1), (2,3), (2,4), (5,4), (2,6), (2,7)]
    summaries = []
    for ports in [16, 32]:
        for repeat in (0., .75):
            experiments = [row for row in rows if row['ports']==ports and row['repeat']==repeat]
            data = np.asarray([[item['values'] for item in row['raw']] for row in experiments])
            means = data[:,:,:,0].reshape(len(experiments), 6 if full else 2, -1, len(METHODS)).mean(axis=1)
            ratios = np.stack([100*(1-means[:,:,first]/means[:,:,second]) for first, second in comparisons],axis=2)
            effect = ratios.mean(axis=1)
            draws = generator.integers(len(effect),size=(3000,len(effect)))
            interval = np.quantile(effect[draws].mean(axis=1),[.025,.975],axis=0).T
            assert data[:,:,:4,1].max()==0 and data[:,:,6:,1].max()==0 and data[:,:,5,1].max() <= 2
            names = list(experiments[0]['settings'])
            result = dict(ports=ports, repeat=repeat, count=experiments[0]['count'], runs=int(data[:,:,0,0].size),
                          mean=effect.mean(axis=0).tolist(), interval=interval.tolist(), names=names,
                          per_circuit=ratios.mean(axis=0).tolist(), breaches=int((data[:,:,4,1]>0).sum()),
                          max_debt=int(data[:,:,4,1].max()), peak=int(data[:,:,2,0].max()),
                          contention=int(data[:,:,2,2].sum()), deferrals=int(data[:,:,2,3].sum()))
            print(ports, repeat, result['runs'], 'k', result['count'], 'unprotected breaches', result['breaches'],
                  'max debt', result['max_debt'], 'deferrals',result['deferrals'], 'mean', np.round(result['mean'],3),
                  'intervals', np.round(interval,3), flush=True)
            summaries.append(result)
    return dict(verified=True, methods=METHODS, measures=['slots','max_debt','contention','deferrals','surplus'],
                comparisons=comparisons, summary=summaries, records=rows)


def run(full):
    rows = []
    for ports in [16, 32]:
        for repeat in (0., .75):
            for trial in range(16 if full else 1):
                rows.append(deployment(ports,repeat,trial,full))
                if trial%4 == 0:
                    print('Deployment',ports, repeat, trial, flush=True)
    return summarize(rows,full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT/'mixed_service_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT/f'mixed_service_{mode}.json').write_text(json.dumps(result, separators=(',', ':')), encoding='utf8')
