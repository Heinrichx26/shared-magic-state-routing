"""Closed-loop, fixed-epoch execution of all shots of a three-component gradient."""

import argparse
import json

import numpy as np
from numba import njit

from gradient_circuits import build
from latency_paths import ROOT
from routing import route
from runtime_closed_loop import digest
from telemetry_study import costs_for, instance


@njit(cache=True)
def run(rank, ready, budgets, gaps, readout, reset, period, injection, short, planned_budgets=None):
    ports=len(budgets); served=np.zeros(ports,np.int64); available=reset+gaps[:,0].copy()
    final=np.zeros(ports,np.int64); order=np.zeros(ports,np.int64); weights=np.zeros(ports)
    planned = budgets if planned_budgets is None else planned_budgets
    multiple=planned.min() if planned.max()!=planned.min() else planned.min()//2
    demand=planned/multiple
    eta=4/np.sqrt(3*multiple); slopes=eta/demand; prefactor=np.log(-np.expm1(-slopes))
    samples=np.zeros((short,ports),np.int64); priorities=np.zeros_like(samples); actual=np.zeros(ports,np.int64)
    for epoch,pattern in enumerate(ready):
        now=(epoch+1)*period
        for port in range(ports):
            weights[port]=prefactor[port]-slopes[port]*served[port]
            index=port
            while index>0 and weights[order[index-1]]<weights[port]:
                order[index]=order[index-1];index-=1
            order[index]=port
        actual[:]=0; prefix=0
        for index,port in enumerate(order):
            if served[port]==3*budgets[port] or available[port]>now:
                continue
            if epoch<short:
                priorities[epoch,port]=ports-index
            new=prefix | (1<<port)
            if rank[new,pattern]>rank[prefix,pattern]:
                actual[port]=1;stage=served[port]%3;served[port]+=1
                available[port]=now+injection+gaps[port,stage+1]
                if stage==2:
                    final[port]=available[port]+readout
                    available[port]=final[port]+reset+gaps[port,0]
            prefix=new
        if epoch<short:
            samples[epoch]=actual
        if np.all(served==3*budgets):
            return final.max(),samples,priorities
    raise ValueError('extend supply sequence')


def study(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    design=ROOT/'data/gradient_design.json'; plan=json.loads(design.read_bytes())
    if full:
        smoke=json.loads((base/'smoke/gradient_task.json').read_bytes()); assert smoke['complete'] and smoke['design']==digest(design)
    cohorts=json.loads((base/scale/'decision_queues.json').read_bytes()); circuits,truth=build()
    gaps=np.array([row['local_cliffords'] for row in circuits],np.int64)*plan['clifford']
    probs=(1+np.array([row['z'] for row in circuits]))/2
    fabric,split,_=instance('two1');cost,patterns=costs_for(fabric,split); raw=cost.reshape((len(cost),-1))
    labels=('certified','product_tie'); clipped=[]; masks=[]; index={tuple(bits):pos for pos,bits in enumerate(patterns)}
    for label in labels:
        mask=np.isin(np.arange(6),cohorts['sites'][label]).astype(np.int64); masks.append(mask)
        clipped.append(np.ascontiguousarray(raw[:,[index[tuple(bits*mask)] for bits in patterns]]))
    repeats=plan['replicates' if full else 'smoke_replicates']; sizes=plan['sizes' if full else 'smoke_sizes']; rows=[]; validated=0
    for multiple in sizes:
        shots={name:multiple*np.array(values,np.int64) for name,values in plan['shots'].items()}
        for condition,law in enumerate(plan['conditions']):
            counts=np.asarray(cohorts['coupling_weights'][law],np.int64); configurations={}; observables={}
            for replicate in range(repeats):
                seed=[plan['seed'],int(full),multiple,condition,replicate]
                rng=np.random.default_rng(seed); ready=np.searchsorted(np.cumsum(counts),rng.integers(counts.sum(),size=40*multiple+1200),side='right')
                for profile_index,(name,budgets) in enumerate(shots.items()):
                    measurement=np.random.default_rng([plan['seed']+1,int(full),multiple,profile_index,replicate])
                    positive=measurement.binomial(budgets,probs); sample_z=2*positive/budgets-1; gradient=(sample_z[:3]-sample_z[3:])/2
                    observables.setdefault(name,[]).append(gradient.tolist())
                    for readout in plan['readout']:
                        values=[]
                        for layout,rank in enumerate(clipped):
                            short=20 if replicate==0 else 0
                            elapsed, sample, priority=run(rank,ready,budgets,gaps,readout,plan['reset'],plan['attempt'],plan['injection'],short)
                            if short:
                                for pattern,expected,weight in zip(ready[:short],sample,priority,strict=True):
                                    actual,_=route(*fabric.arguments(),patterns[pattern]*masks[layout],weight)
                                    assert np.array_equal(expected,actual); validated+=1
                            values.append(int(elapsed))
                        configurations.setdefault((name,readout),[]).append(values)
            for (name,readout),values in configurations.items():
                times=np.asarray(values); average=times.mean(0); saving=average[1]-average[0]
                random=np.random.default_rng([6139752,multiple,condition,readout]); draws=random.integers(repeats,size=(plan['resamples'],repeats))
                totals=times[draws].sum(1); intervals=np.quantile(100*(1-totals[:,0]/totals[:,1]),[.025,.975]); startup=plan['commissioning_epochs']*plan['attempt']
                var=4*probs*(1-probs); variances=(var[:3]/shots[name][:3]+var[3:]/shots[name][3:])/4
                estimates=np.asarray(observables[name]); rmse=np.sqrt(((estimates-np.asarray(truth))**2).mean(axis=0))
                rows.append(dict(multiple=multiple,law=law,profile=name,readout=readout,means=average.tolist(),durations=values,
                                 reduction_pct=100*(1-average[0]/average[1]),interval_pct=intervals.tolist(),
                                 breakeven_jobs=int(np.ceil(startup/saving)) if saving>0 else None,gradient_se=np.sqrt(variances).tolist(),
                                 gradient_rmse=rmse.tolist(),gradient_mean=estimates.mean(axis=0).tolist()))
            print(scale,multiple,law,'conditions',len(configurations),flush=True)
    out=dict(complete=True,design=digest(design),labels=labels,replicates=repeats,flow_checks=validated,circuits=circuits,gradient=truth,rows=rows)
    (base/scale/'gradient_task.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));study(parser.parse_args().scale)
