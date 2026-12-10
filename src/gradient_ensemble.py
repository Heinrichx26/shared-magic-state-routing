"""Evaluate all tied factory layouts on sampled uniform-marginal supply laws."""

import argparse
import json
from itertools import permutations

import numpy as np

from gradient_task import build, run
from latency_paths import ROOT
from telemetry_study import costs_for, instance


def study(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    if full:
        assert json.loads((base/'smoke/gradient_ensemble.json').read_bytes())['complete']
    layouts=json.loads((base/scale/'layout_dominance.json').read_bytes())['capacity_counts']; labels=sorted(layouts)
    assert labels[0]=='12356' and len(labels)==4
    fabric,split,demand=instance('two1'); cost,patterns=costs_for(fabric,split); lookup={tuple(row):index for index,row in enumerate(patterns)}
    ranks=[]
    for label in labels:
        mask=np.isin(np.arange(6),[int(char)-1 for char in label]); retained=[lookup[tuple(bits*mask)] for bits in patterns]
        ranks.append(np.ascontiguousarray(cost.reshape((len(cost),-1))[:,retained]))
    circuits,_=build(); gaps=np.array([row['local_cliffords'] for row in circuits],np.int64)
    generator=np.random.default_rng([839796141,int(full)]); catalogue=np.array(list(permutations(range(8))),np.int8)
    count=256 if full else 8; multiple=2048 if full else 32; selected=generator.choice(len(catalogue),count,replace=False)
    patterns=np.array(patterns); assert np.array_equal(patterns[:8,:3],np.broadcast_to(patterns[0,:3],(8,3)))
    rows=[]
    for index in selected:
        active=8*np.arange(8)+catalogue[index]; times=[]
        for repeat in range(4 if full else 2):
            random=np.random.default_rng([89621639,int(full),int(index),repeat]); ready=active[random.integers(8,size=40*multiple+1200)]
            times.append([int(run(rank,ready,multiple*np.array(demand),gaps,11,1,11,2,0)[0]) for rank in ranks])
        rows.append(dict(permutation=int(index),durations=times))
    sums=np.array([row['durations'] for row in rows]).mean(1); means=sums.mean(0); control=means.mean()
    draw=generator.integers(count,size=(10000,count)); totals=sums[draw].mean(1); pct=100*(1-totals[:,0]/totals.mean(1))
    result=dict(complete=True,labels=labels,multiple=multiple,laws=count,streams=len(rows[0]['durations']),mean_steps=means.tolist(),
                uniform_tie_pct=100*(1-means[0]/control),interval_pct=np.quantile(pct,[.025,.975]).tolist(),rows=rows)
    (base/scale/'gradient_ensemble.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print(scale,count,result['uniform_tie_pct'],result['interval_pct'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));study(parser.parse_args().scale)
