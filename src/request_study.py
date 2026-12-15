"""Release-once service, storage and circuit tests on common random inputs."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from math import ceil
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from design import budget, reserve_curve, round_placement, top, value, weights
from dependency import protected
from frontier import circuit, remap
from public_inputs import NAMES
from replay import OUT
from request_queue import POLICIES, measure, replay


def kernel(kind, width=32, rounds=8):
    operations = []
    injection = []
    random = np.random.default_rng(91247)

    def add(wires, magic=False):
        operations.append(tuple(map(int, wires)))
        injection.append(magic)

    for step in range(rounds):
        if kind == 'ising':
            for parity in (0, 1):
                for left in range(parity, width, 2):
                    edge = (left, (left+1) % width)
                    add(edge)
                    add(edge[1:], True)
                    add(edge)
            for wire in range(width):
                add([wire])
                add([wire], True)
                add([wire])
        elif kind == 'parity':
            for block in random.permutation(width).reshape(-1, 4):
                for wire in block[:3]:
                    add([wire, block[3]])
                add(block[3:], True)
                for wire in block[2::-1]:
                    add([wire, block[3]])
        elif kind == 'checks':
            for wire in range(width//2):
                add([wire], True)
                add([wire, wire+width//2])
            for wire in range(width//2):
                add([(wire+1) % (width//2), wire+width//2])
            for wire in range(width//2, width):
                add([wire])
        elif kind == 'mix':
            for wire in range(width):
                add([wire], True)
            for pair in random.permutation(width).reshape(-1, 2):
                add(pair)
        else:
            raise ValueError(kind)
    adjacency = [[] for operation in operations]
    previous = {}
    degrees = []
    counts = np.zeros((width, width), dtype=int)
    magic = np.zeros(width, dtype=int)
    for index, wires in enumerate(operations):
        parents = {previous[wire] for wire in wires if wire in previous}
        degrees.append(len(parents))
        for parent in sorted(parents):
            adjacency[parent].append(index)
        for wire in wires:
            previous[wire] = index
        if len(wires) == 2:
            counts[wires] += 1
            counts[wires[::-1]] += 1
        if injection[index]:
            magic[wires[0]] += 1
    graph = (-np.asarray(injection, dtype=np.int64), np.array(degrees, np.int32),
             np.cumsum([0]+list(map(len, adjacency)), dtype=np.int32),
             np.array([child for group in adjacency for child in group], np.int32), width)
    return graph, operations, counts, magic


@lru_cache(None)
def workload(name):
    return circuit(name) if name in NAMES else kernel(name)


def supply_trace(ports, rates, repeat, seed, size, regime):
    pair_rng, factory_rng, branch_rng, clock_rng, stock_rng, intact_rng = [
        np.random.default_rng(stream) for stream in np.random.SeedSequence(seed).spawn(6)]
    digits = 1 << np.arange(ports, dtype=np.int64)
    fresh = pair_rng.random((size, ports)) < rates
    factory = factory_rng.binomial(ports, .5, size).astype(np.int32)
    if regime == 'opposite':
        factory = ports-fresh.sum(axis=1, dtype=np.int32)
    if regime == 'phased':
        fresh &= (np.arange(size)[:, None]+np.arange(ports)) % 3 != 0
    if regime == 'branches':
        fresh &= np.repeat(branch_rng.random((size, 2)) < .8, ports//2, axis=1)
    clock = np.maximum.accumulate(np.arange(size)*(clock_rng.random(size) >= repeat))
    if regime == 'phased':
        clock = np.arange(size)
    surviving = np.cumsum(stock_rng.random((size, ports)) >= .05, axis=1, dtype=np.int16)
    intact = (intact_rng.random((size, ports)) < .95**2) @ digits
    return factory[clock], (fresh @ digits)[clock], surviving, intact


def options(groups, interactions, rates, repeat, count):
    membership = np.eye(len(rates), dtype=int)[groups]
    paired = membership.T @ interactions @ membership
    np.fill_diagonal(paired, 0)
    traffic = {tuple(edge):float(paired[tuple(edge)]) for edge in np.argwhere(np.triu(paired, 1))}
    single, shared, base = weights(traffic, rates, repeat, .05)
    scores = single.copy()
    duration = np.zeros(len(rates))
    for edge, overlap in shared.items():
        scores[list(edge)] += overlap
        duration[list(edge)] += traffic[edge]*(1+(1/np.prod(np.asarray(rates)[list(edge)])-1)/(1-repeat))
    plan, bound, _ = round_placement(single, shared, count) if shared else (top(scores, count), 0., 0)
    return dict(coverage=plan, marginal=top(scores,count), duration=top(duration,count),
                volume=top(paired.sum(axis=0),count)), (scores, single, shared, base, bound, duration)


def placement_audit(full):
    records = []
    source = json.loads((OUT/('mixed_service_full.json' if full else 'mixed_service_smoke.json')).read_bytes())
    for row in source['records']:
        ports = row['ports']
        for label, settings in row['settings'].items():
            name, order = label.rsplit('_', 1)
            graph, _, interaction, _ = workload(name)
            positions = np.arange(graph[-1])
            groups = positions % ports if order == 'cyclic' else positions*ports//graph[-1]
            layouts, params = options(groups, interaction, row['rates'], row['repeat'], row['count'])
            scores, single, shared, base, bound, duration = params
            for key, index in zip(('coverage','volume','duration','marginal'), (2,1,6,7)):
                original = settings[index][1]
                assert original.bit_count() == row['count'] and 0 <= original < 1 << ports
                if layouts[key] != original:
                    assert key in ('duration', 'marginal'), (label, key, layouts[key], original)
                    ranking = scores if key == 'marginal' else duration
                    changed = [port for port in range(ports) if (layouts[key]^original) >> port & 1]
                    assert np.allclose(ranking[changed],ranking[changed[0]],rtol=1e-13,atol=1e-12)
                    layouts[key] = original
            mask = layouts['marginal']
            internal = np.zeros(ports)
            for edge, overlap in shared.items():
                if all(mask >> int(port) & 1 for port in edge):
                    internal[list(edge)] += overlap
            chosen = [port for port in range(ports) if mask >> port & 1]
            others = [port for port in range(ports) if not mask >> port & 1]
            penalty = sum(internal)/2
            gap = max(0., max(scores[others])-min((scores-internal)[chosen]))
            gain = value(single,shared,layouts['coverage'])-value(single,shared,mask)
            assert gain <= min(penalty, gap*len(chosen))+1e-5
            lengths = [event['values'] for event in row['raw'] if event['name']==label]
            totals = [sum(run[index][0] for run in lengths) for index in (2,1,6,7)]
            records.append([ports,row['repeat'],row['trial'],label, bool(gap < 1e-10),
                            bool(mask==layouts['coverage']),float(penalty/base),float(gain/base),totals])
    return records


def overlap_test(full):
    rows = []
    ports = 16
    for rate in ((.15,.25,.5,.8) if full else (.5,)):
        for skew in ((1.02,1.1,1.25,1.5,2.) if full else (1.1,)):
            traffic = {(port,port+1): skew if port < 8 else 1. for port in range(0,ports,2)}
            single, shared, base = weights(traffic, (rate,)*ports, 0., .05)
            rank = 255
            plan, upper, _ = round_placement(single, shared, 8)
            optimum = max(value(single,shared,sum(1 << index for index in group)) for group in combinations(range(ports),8))
            assert abs(optimum-value(single,shared,plan)) < 1e-7
            assert abs(optimum-upper)<1e-7
            rows.append([rate,skew,base-value(single,shared,rank),base-optimum,
                         shared[8,9]/(shared[8,9]+single[8])])
    return rows


def check_trace():
    for regime in ('opposite','independent','branches','phased'):
        short, long = [supply_trace(8,(.2,.8)*4,.75,[3001],size,regime) for size in (53,117)]
        assert all(np.array_equal(prefix, extended[:53]) for prefix,extended in zip(short,long))
    graph = (np.array([-1, -1, 3],np.int64),np.zeros(3,np.int32),np.zeros(4,np.int32),np.array([],np.int32),3)
    inputs = (np.ones(6,np.int32),np.full(6,3,np.int64),np.tile(np.array([1,2],np.int16),(6,1)),np.full(6,3,np.int64))
    for index in (0,3):
        elapsed, start, end, reference, early = replay(*graph,1,1,*inputs,index)
        assert elapsed == 3 and list(reference)==[0,1,-1] and not early
        assert list(end)==([1,2,0] if index==0 else [0,1,2])
    late_graph = (np.array([-1,-2,5],np.int64),graph[1],graph[2],graph[3],3)
    stream = (np.ones(4,np.int32),np.full(4,7,np.int64),np.tile(np.array([1,2,3],np.int16),(4,1)),np.full(4,7,np.int64))
    assert measure(late_graph,0,0,stream,'aggregate')['late']==1
    assert measure(late_graph,0,0,stream,'deadline')['late']==0
    return True


def summarize(rows):
    outputs = []
    for regime, lifetime, policy in sorted({(row['regime'],row['life'],row['policy']) for row in rows}):
        batch = [row for row in rows if (row['regime'],row['life'],row['policy'])==(regime,lifetime,policy)]
        hist = Counter()
        for row in batch:
            hist.update(dict(enumerate(row['wait'])))
        total = sum(hist.values())
        assert total == sum(row['requests'] for row in batch)
        quantiles = [next(place for place in sorted(hist) if sum(hist[key] for key in hist if key<=place)>=ceil(level*total)) for level in (.95,.99)]
        summary = dict(regime=regime,life=lifetime,policy=policy,runs=len(batch),requests=total,
                       late=sum(row['late'] for row in batch),over8=sum(row['over8'] for row in batch),
                       mean=sum(key*value for key,value in hist.items())/total, tail=quantiles,
                       time=mean(row['slots']/row['gate_slots'] for row in batch),
                       worst=mean(max(module[2]/module[1] for module in row['modules']) for row in batch))
        outputs.append(summary)
        print(regime,lifetime,policy,len(batch),total,summary['late'],round(summary['mean'],3),quantiles,
              round(summary['time'],5),round(summary['worst'],4),flush=True)
    return outputs


def evaluate(full):
    assert check_trace()
    rows = []
    examples = {}
    diagnostics = placement_audit(full)
    stress = overlap_test(full)
    print('layouts, certified, identical',len(diagnostics),sum(row[4] for row in diagnostics),sum(row[5] for row in diagnostics))
    print('stress',[(row[0],row[1],round(100*(1-row[3]/row[2]),3)) for row in stress if row[1]==1.1])
    names = list(NAMES)+['ising','parity','checks','mix'] if full else ['adder_n28','parity']
    regimes = [('opposite',1),('independent',1),('independent',3),('branches',1),('phased',1)]
    for ports in ([8,16] if full else [8]):
        for trial in range(6 if full else 1):
            rates = tuple(np.random.default_rng([741,ports,trial]).permutation([.2,.8]*(ports//2)).tolist())
            for name in names:
                graph, operations, interactions, injections = workload(name)
                groups = np.arange(graph[-1]) % ports if trial%2 else np.arange(graph[-1])*ports//graph[-1]
                mapped = remap(graph,operations,groups)
                for repeat in (0.,.75):
                    loss = reserve_curve(ports,repeat,.05,rates=rates)
                    count = budget(loss,(loss[0]+loss[-1])/2)
                    capacity = ports-2*count
                    layouts = options(groups,interactions,rates,repeat,count)[0]
                    for regime,life in regimes:
                        if regime=='phased' and repeat:continue
                        for draw in range(3 if full else 1):
                            seed = [681941,ports,trial,draw]
                            length = 8192 if not full else 16384
                            while True:
                                inputs = supply_trace(ports,rates,repeat,seed,length,regime)
                                try:
                                    values = [measure(mapped,capacity,layouts['coverage'],inputs,policy,life) for policy in POLICIES]
                                    break
                                except ValueError as error:
                                    if 'Insufficient input' not in str(error) or length>=524288:raise
                                    length *= 2
                            for index,(policy,result) in enumerate(zip(POLICIES,values)):
                                if life==1 and index<3:
                                    expected = protected(*mapped,capacity,layouts['coverage'],*inputs,(-1,0,-2)[index])
                                    assert expected[0]==result['slots']
                                assert result['requests']==int(injections.sum())
                                if name=='adder_n28' and ports==8 and trial==draw==0 and repeat==.75 and regime=='branches':
                                    _, released, completed, dedicated, _ = replay(*mapped,capacity,layouts['coverage'],*inputs,index,life)
                                    examples[policy] = [[int(node),int(-mapped[0][node]).bit_length()-1,int(released[node]),
                                                         int(completed[node]),int(dedicated[node])] for node in np.flatnonzero(mapped[0]<0)]
                                    assert sum(record[3]>record[4] for record in examples[policy])==result['late']
                                rows.append(dict(name=name,ports=ports,trial=trial,draw=draw,repeat=repeat,life=life,
                                                 regime=regime,policy=policy,gate_slots=values[0]['slots'],length=length,
                                                 layout=layouts['coverage'],capacity=capacity,**result))
            print('completed',ports,trial,len(rows),flush=True)
    return dict(verified=True,summary=summarize(rows),records=rows,placements=diagnostics,overlap=stress,examples=examples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'request_study_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        result = evaluate(mode=='full')
    (OUT/f'request_study_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
