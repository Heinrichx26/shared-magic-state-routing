"""Paired queue trajectories for five-output layouts tied under independent supply."""

import argparse
import json
from fractions import Fraction

import numpy as np
from numba import njit

from routing import route
from telemetry_study import ROOT, analyze, costs_for, instance


@njit(cache=True)
def queue_trajectory(rank, arrivals, ready, checkpoints):
    ports = arrivals.shape[1]
    queue = np.zeros(ports, dtype=np.int64)
    history = np.zeros((len(checkpoints),ports), dtype=np.int64)
    index = 0
    for frame in range(len(ready)):
        queue += arrivals[frame]
        priority = queue*(ports+1) + (np.arange(ports)+frame)%ports
        prefix = 0
        for port in np.argsort(-priority):
            if queue[port] > 0:
                expanded = prefix | (1 << port)
                queue[port] -= rank[expanded,ready[frame]] - rank[prefix,ready[frame]]
                prefix = expanded
        if frame+1 == checkpoints[index]:
            history[index] = queue
            index += 1
    return history


def study(scale):
    directory = ROOT/'results/assessment'/scale
    full = scale=='full'
    if full:
        assert json.loads((directory.parent/'smoke/decision_queues.json').read_bytes())['complete']
    fabric, split, demand = instance('two1')
    costs, patterns = costs_for(fabric,split)
    raw_ranks = costs.reshape((len(costs),-1))
    selected = {'certified':[0,1,2,4,5], 'product_tie':[0,1,3,4,5]}
    index = {tuple(bits):count for count,bits in enumerate(patterns)}
    profile, clipped, masks = {}, {}, {}
    supply = np.full(8,8,dtype=np.int64)
    for label, sites in selected.items():
        masks[label] = np.array([int(site in sites) for site in range(6)])
        retained=[index[tuple(bits*masks[label])] for bits in patterns]
        clipped[label]=np.ascontiguousarray(raw_ranks[:,retained])
        profile[label]=analyze(clipped[label].reshape(costs.shape),patterns,supply,supply,demand)
    adversary=profile['product_tie']['limiting']
    bottleneck=adversary['mask']
    ports=[port for port in range(6) if bottleneck>>port&1]
    laws={'independent':np.ones(64,dtype=np.int64),'bottleneck':np.array(adversary['coupling']).ravel()}
    frames=65536 if full else 1024
    checkpoints=np.array([frames//16,frames//4,frames],dtype=np.int64)
    exact={}
    records=[]
    for name,weights in laws.items():
        exact[name]={}
        for label,matrix in clipped.items():
            scales=[Fraction(int(values@weights), int(weights.sum())*sum(size for idx,size in enumerate(demand) if mask>>idx&1))
                    for mask,values in enumerate(matrix[1:],1)]
            exact[name][label]=str(min(scales))
        for seed in range(32 if full else 2):
            generator=np.random.default_rng(801283+seed)
            ready=np.searchsorted(np.cumsum(weights),generator.integers(int(weights.sum()),size=frames),side='right')
            arrivals=(generator.random((frames,6)) < np.array(demand)/5).astype(np.int64)
            record=dict(law=name,seed=801283+seed,arrivals=arrivals.sum(axis=0).tolist(),configurations={})
            for label,matrix in clipped.items():
                history=queue_trajectory(matrix,arrivals,ready,checkpoints)
                if seed==0:
                    period=64
                    short=np.arange(1,period+1,dtype=np.int64)
                    check=queue_trajectory(matrix,arrivals[:period],ready[:period],short)
                    queue=np.zeros(6,dtype=np.int64)
                    for frame in range(period):
                        queue+=arrivals[frame]
                        priority=np.where(queue>0,queue*7+(np.arange(6)+frame)%6,0)
                        delivered,_=route(*fabric.arguments(),patterns[ready[frame]]*masks[label],priority)
                        queue-=delivered
                        assert np.array_equal(queue,check[frame])
                excess=[int(arrivals[:stop,ports].sum()-matrix[bottleneck,ready[:stop]].sum()) for stop in checkpoints]
                assert np.all(history[:,ports].sum(axis=1)>=np.maximum(excess,0))
                record['configurations'][label]=dict(backlogs=history.tolist(),excess_arrivals_into_cut=excess)
            records.append(record)
    result=dict(complete=True, demand=demand, target='1/5', sites=selected, cut_ports=ports, exact_rates=exact,
                coupling_weights={name:value.tolist() for name,value in laws.items()},
                checkpoints=checkpoints.tolist(), rows=records)
    (directory/'decision_queues.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    for name in laws:
        subset=[row for row in records if row['law']==name]
        print(scale,name,'end backlog medians', {label:float(np.median([sum(row['configurations'][label]['backlogs'][-1])
                                                                       for row in subset])) for label in selected})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    study(parser.parse_args().scale)
