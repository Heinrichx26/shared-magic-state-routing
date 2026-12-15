"""Paired evaluation of circuit partitioning and network design methods."""

import argparse
from functools import lru_cache
import json
import re

import numpy as np
from threadpoolctl import threadpool_limits

import chen_partition
import chehimi_search
import lar_mapping
import prielinger_search
import uniq_mapping
from wire_exchange import exchange, matrix
from dependency import precedence, protected
from design import budget, reserve_curve, round_placement, weights
from joint_layout import Layout
from mixed_service import samples
from public_inputs import DATA, NAMES
from replay import OUT


@lru_cache(None)
def circuit(name):
    path = DATA/(name+'.cliffordt.qasm')
    graph = precedence(path,'cyclic',8,False)[1]
    width = graph[-1]
    interactions = np.zeros((width,width),dtype=int)
    injections = np.zeros(width,dtype=int)
    operations = []
    for line in path.read_text(encoding='ascii').splitlines():
        kind = line.split()[0]
        if kind in ('OPENQASM','include','qreg','creg','barrier'):
            continue
        wires = tuple(int(value) for value in re.findall(r'q\[(\d+)\]',line))
        operations.append(wires)
        if kind=='cx':
            first, second = wires
            interactions[first,second] += 1
            interactions[second,first] += 1
        if kind in ('t','tdg'):
            injections[wires[0]] += 1
    assert len(operations)==len(graph[0]) and injections.sum()==(graph[0]<0).sum()
    return graph, operations, interactions, injections


def remap(graph, operations, groups):
    values = np.zeros(len(operations),dtype=np.int64)
    for index, wires in enumerate(operations):
        first = int(groups[wires[0]])
        if len(wires)==2 and first!=groups[wires[1]]:
            values[index] = (1 << first) | (1 << int(groups[wires[1]]))
        elif graph[0][index]<0:
            values[index] = -(1 << first)
    return (values,*graph[1:])


def model(groups, gates, injections, rates, count, repeat):
    membership = np.eye(len(rates),dtype=int)[groups]
    paired = membership.T @ gates @ membership
    grouped = membership.T @ injections
    layout = Layout(paired,grouped,rates,count,repeat,.05)
    traffic = {(int(first),int(second)):int(mass) for first,second,mass in zip(layout.left,layout.right,layout.calls)}
    single, shared, _ = weights(traffic,rates,repeat,.05)
    mask = round_placement(single,shared,count)[0]
    return layout,layout.initial(mask)


@lru_cache(None)
def partition(name, ports):
    interactions = circuit(name)[2]
    return chen_partition.assign(interactions,ports,[417377, len(interactions),ports])


def plans(name, ports, rates, repeat, count, trial, full):
    graph, operations, interactions, injections = circuit(name)
    capacity = np.bincount(np.arange(graph[-1])%ports, minlength=ports)
    costs = 1+(1/np.outer(rates,rates)-1)/(1-repeat)
    np.fill_diagonal(costs,0.)
    candidates = dict(uniq=uniq_mapping.assign(interactions,capacity,costs),
                      lar=lar_mapping.assign(interactions,capacity,rates), chen=partition(name,ports))
    settings = {}
    base = None
    for tag, groups in candidates.items():
        assert np.ptp(np.bincount(groups,minlength=ports)) <= 1
        layout, point = model(groups,interactions,injections,rates,count,repeat)
        permutation, mask = layout.realize(point)
        assert np.array_equal(permutation,np.arange(ports))
        settings[tag] = (groups,mask,layout.evaluate(point[None,:])[0])
        if tag=='chen':
            base = layout,point,groups
    layout, initial, groups = base
    seed = [618339,ports,graph[-1],trial]
    limit = 256 if ports==8 else 512
    warm = initial.copy()
    history = {}
    for tag, search in [('anneal',chehimi_search.optimize),('surrogate',prielinger_search.optimize),
                        ('permute',None),('joint',None)]:
        before = layout.count
        if search is not None:
            found = search(layout.evaluate, layout.seeds(warm), np.random.default_rng(seed), limit)
        else:
            found = layout.improve(warm,limit,tag=='joint')
        history[tag] = layout.count-before
        assert history[tag] <= limit
        assignment, installed = layout.realize(found)
        settings[tag] = (assignment[groups],installed,layout.evaluate(found[None,:])[0])
    if ports == 8:
        best, floor, cardinality = layout.exhaustive()
        assignment, installed = layout.realize(best)
        settings['exact'] = (assignment[groups],installed,floor)
        history['enumerated'] = cardinality
        assert all(setting[2] >= floor-1e-6 for tag, setting in settings.items() if tag not in ('lar','uniq'))
    for tag in ['joint','anneal','surrogate','chen','uniq','lar']:
        mapped, installed, cost = settings[tag]
        pair, access = matrix(rates,installed,repeat,.05)
        updated, path = exchange(interactions,injections,mapped,pair,access)
        assert abs(path[0]-cost)<1e-6
        settings[tag+'_swap'] = (updated,installed,path[-1])
        history[tag+'_moves'] = len(path)-1
    observed = {}
    for tag,(mapped,mask,objective) in settings.items():
        assert np.ptp(np.bincount(mapped,minlength=ports)) <= 1
        current = remap(graph,operations,mapped)
        observed[tag] = dict(groups=mapped.tolist(), mask=mask, score=float(objective),
                             remote=int((current[0]>0).sum()), runs=[])
    assert len({row['remote'] for tag,row in observed.items() if tag not in ('lar','uniq') and not tag.endswith('_swap')}) == 1
    return observed,history


def run_case(name, ports, repeat, trial, full):
    rates = tuple(np.random.default_rng([982618,ports,trial+10*int(full)]).permutation([.2,.8]*(ports//2)).tolist())
    losses = reserve_curve(ports,repeat,.05,rates=rates)
    count = budget(losses,(losses[0]+losses[-1])/2)
    capacity = ports-2*count
    methods, history = plans(name,ports,rates,repeat,count,trial,full)
    graph, operations = circuit(name)[:2]
    mappings = {tag:remap(graph,operations,row['groups']) for tag,row in methods.items()}
    for draw in range(12 if full else 2):
        chunks = []
        inputs = None
        for tag,row in methods.items():
            while True:
                if inputs is None:
                    chunks.append(samples(ports,rates,repeat,[182077,ports,trial+10*int(full),draw,len(chunks)],32768))
                    assert len(chunks) <= 40
                    inputs = tuple(np.concatenate(items) for items in zip(*chunks)) if len(chunks)>1 else chunks[0]
                values = protected(*mappings[tag],capacity,row['mask'],*inputs,0)
                if values[0]>0:
                    break
                inputs = None
            assert values[1]==0
            row['runs'].append(values[0])
    return dict(name=name,ports=ports,repeat=repeat,trial=trial,rates=rates,count=count,methods=methods,history=history)


def report(records):
    for ports in (8,16):
        cells = [row for row in records if row['ports']==ports]
        print('ports',ports,'cases',len(cells), flush=True)
        for tag in cells[0]['methods']:
            speed = [100*(1-np.mean(row['methods']['joint_swap']['runs'])/np.mean(row['methods'][tag]['runs'])) for row in cells]
            gap = [100*(1-row['methods']['joint_swap']['score']/row['methods'][tag]['score']) for row in cells]
            print(tag, 'time/score',round(np.mean(speed),3), round(np.mean(gap),3), 'wins',int(np.sum(np.array(speed)>0)),flush=True)


def run(full):
    tests = uniq_mapping.just_in_time([(0,1),(0,2),(1,3),(2,3)], [[],[],[],[1,2]], [0,1,2,3], [1]*4, 4)
    assert tests == [0,1,1,2]
    records = []
    with threadpool_limits(limits=1):
        for ports in (8,16):
            for name in (NAMES if full else ['adder_n28','multiplier_n45']):
                for repeat in ((0.,.75) if full else [.75]):
                    for trial in range(4 if full else 1):
                        records.append(run_case(name,ports,repeat,trial,full))
                print('Evaluated',ports,name,flush=True)
    report(records)
    return dict(verified=True,records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT/'frontier_smoke.json').read_bytes())['verified']
    result = run(mode == 'full')
    (OUT/f'frontier_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
