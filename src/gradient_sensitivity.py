"""Preserve each measurement budget while changing the port map and the cross-bank law."""

import argparse
import json

import numpy as np

from gradient_task import build, run
from latency_paths import ROOT
from runtime_closed_loop import digest
from telemetry_study import costs_for, instance


def study(scale):
    full = scale=='full'; base=ROOT/'results/assessment'; path=ROOT/'data/gradient_design.json'
    if full:
        assert json.loads((base/'smoke/gradient_sensitivity.json').read_bytes())['design']==digest(path)
    inputs=json.loads((base/scale/'decision_queues.json').read_bytes()); plan=json.loads(path.read_bytes())
    fabric,split,demand=instance('two1'); cost,patterns=costs_for(fabric,split)
    lookup={tuple(row):index for index,row in enumerate(patterns)}; layouts=[]
    for label in ('certified','product_tie'):
        mask=np.isin(np.arange(6),inputs['sites'][label]); retained=[lookup[tuple(row*mask)] for row in patterns]
        layouts.append(np.ascontiguousarray(cost.reshape((len(cost),-1))[:,retained]))
    circuits,_=build(); gaps=np.array([row['local_cliffords'] for row in circuits],np.int64); weights=inputs['coupling_weights']
    product=np.ones(64); bottleneck=np.array(weights['bottleneck']); sizes=[512,8192] if full else [32]
    replicates=64 if full else 4; rows=[]
    for multiple in sizes:
        original=multiple*np.array(demand,np.int64)
        for index,fraction in enumerate((0.,.25,.5,.75,1.)):
            probabilities=(1-fraction)*product/product.sum()+fraction*bottleneck/bottleneck.sum()
            records=[]
            for replicate in range(replicates):
                generator=np.random.default_rng([19640781,int(full),index,multiple,replicate]); ready=np.searchsorted(probabilities.cumsum(),generator.random(40*multiple+1200),side='right'); values=[]
                for mapping in (np.arange(6),np.array([3,4,5,0,1,2])):
                    for rank in layouts:
                        end,_,_=run(rank,ready,original[mapping],gaps[mapping],11,1,11,2,0);values.append(int(end))
                records.append(values)
            durations=np.array(records); generator=np.random.default_rng([39681651,index,multiple]); draws=generator.integers(replicates,size=(10000,replicates))
            totals=durations[draws].sum(1); means=durations.mean(0)
            contrasts={}
            for name,left,right in [('original',0,1),('swapped',2,3),('swap_on_A',2,0),('swap_on_B',3,1)]:
                contrasts[name]=dict(pct=100*(1-means[left]/means[right]),interval=np.quantile(100*(1-totals[:,left]/totals[:,right]),[.025,.975]).tolist())
            rows.append(dict(multiple=multiple,fraction=fraction,durations=records,means=means.tolist(),contrasts=contrasts))
            print(scale,multiple,fraction,round(contrasts['original']['pct'],3),round(contrasts['swapped']['pct'],3),flush=True)
    (base/scale/'gradient_sensitivity.json').write_text(json.dumps(dict(complete=True,design=digest(path),replicates=replicates,rows=rows),indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));study(parser.parse_args().scale)
