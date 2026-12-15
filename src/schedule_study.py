"""Evaluate fixed assignments with nominal gate times and common per-request protection."""

import argparse
import json

import numpy as np

from frontier import circuit, remap
from queue_optimum import benchmark
from replay import OUT
from request_queue import replay
from request_study import supply_trace
from uniq_mapping import just_in_time


def nominal(mapped, operations, groups, ports):
    parents = [[] for operation in operations]
    for node, start in enumerate(mapped[2][:-1]):
        for child in mapped[3][start:mapped[2][node+1]]:
            parents[child].append(node)
    order = just_in_time(operations,parents,groups,[1]*ports,len(operations))
    assert all(order[node]>order[parent] for node,preceding in enumerate(parents) for parent in preceding)
    return np.array(order,np.int32)


def evaluate(mode):
    full = mode=='full'
    exact = benchmark(full)
    layouts, tests = [json.loads((OUT/f'{name}_{mode}.json').read_bytes())['records'] for name in ('frontier','validation')]
    records = []
    labels = ['greedy','portfolio','critical']
    for layout, test in zip(layouts,tests,strict=True):
        name, ports, repeat, trial = [layout[field] for field in ('name','ports','repeat','trial')]
        assert all(layout[field]==test[field] for field in ('name','ports','repeat','trial'))
        graph, operations = circuit(name)[:2]
        methods = []
        for tag in ['uniq',test['selected']['portfolio'],test['selected']['critical']]:
            if tag in test['paths']:
                groups, mask = test['paths'][tag]
            else:
                entry = layout['methods'][tag]
                groups, mask = entry['groups'],entry['mask']
            mapped = remap(graph,operations,groups)
            assert mask.bit_count()==layout['count']
            methods.append((mapped,mask,nominal(mapped,operations,groups,ports)))
        capacity = ports-2*layout['count']
        for regime in ('independent','branches'):
            for draw in range(8 if full else 1):
                size = 16384
                while True:
                    inputs = supply_trace(ports,layout['rates'],repeat,[163459,ports,trial,draw],size,regime)
                    try:
                        slots = []
                        for mapped, mask, order in methods:
                            for gate_order in (None,order):
                                elapsed = replay(*mapped,capacity,mask,*inputs,3,1,gate_order)[0]
                                slots.append(int(elapsed))
                        break
                    except ValueError as error:
                        if 'Insufficient input' not in str(error) or size>=524288:
                            raise
                        size *= 2
                records.append(dict(name=name,ports=ports,repeat=repeat,trial=trial,regime=regime,draw=draw,times=slots))
        if len(records)%256==0:
            print('completed',len(records),flush=True)
    contrasts = []
    for ports in (8,16):
        for regime in ('independent','branches'):
            matrix = np.array([row['times'] for row in records if row['ports']==ports and row['regime']==regime])
            means = matrix.reshape(-1,8 if full else 1,6).mean(axis=1)
            ratios = 100*(1-means[:,4:5]/means)
            print('comparison',ports,regime,len(means),ratios.mean(axis=0).round(4),flush=True)
            contrasts.append(dict(ports=ports,regime=regime,average=ratios.mean(axis=0).tolist(),wins=(ratios>0).sum(axis=0).tolist()))
    return dict(verified=True,exact=exact,methods=labels,records=records,contrasts=contrasts)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    stage = parser.parse_args().mode
    if stage=='full':
        assert json.loads((OUT/'schedule_study_smoke.json').read_bytes())['verified']
    results = evaluate(stage)
    (OUT/f'schedule_study_{stage}.json').write_text(json.dumps(results,separators=(',',':')),encoding='utf-8')
