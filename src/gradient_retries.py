"""Time to fixed accepted-shot counts under heralded, outcome-independent erasures."""

import argparse
import json

import numpy as np

from gradient_task import build, run
from latency_paths import ROOT
from telemetry_study import costs_for, instance


def study(scale):
    full = scale == 'full'; base = ROOT/'results/assessment'
    if full:
        assert json.loads((base/'smoke/gradient_retries.json').read_bytes())['complete']
    config = json.loads((base/scale/'decision_queues.json').read_bytes())
    fabric, split, demand = instance('two1'); cost, patterns = costs_for(fabric,split)
    lookup = {tuple(row):index for index,row in enumerate(patterns)}; ranks=[]
    for name in ('certified','product_tie'):
        active = np.isin(np.arange(6),config['sites'][name]); indices=[lookup[tuple(bits*active)] for bits in patterns]
        ranks.append(np.ascontiguousarray(cost.reshape(len(cost),-1)[:,indices]))
    circuits,_=build(); gaps=np.array([row['local_cliffords'] for row in circuits],np.int64)
    large=8192 if full else 32; wanted=large*np.array(demand,np.int64); repeats=64 if full else 4
    grid=[(0.,0.),(.05,.05),(.01,0.),(.03,0.),(.05,0.),(.06,0.),(.07,0.)]; scenarios={}
    for law in ('independent','bottleneck'):
        counts=np.array(config['coupling_weights'][law]); rows=[[] for _ in grid]
        for repeat in range(repeats):
            random=np.random.default_rng([91741361,int(full),repeat]); ready=np.searchsorted(counts.cumsum(),random.integers(counts.sum(),size=48*large+1800),side='right')
            flags=[random.random(int(2*quota)+256) for quota in wanted]; saved={}
            for index,rates in enumerate(grid):
                times=[]
                for lane,rate in enumerate(rates):
                    if (lane,rate) not in saved:
                        needed=np.array([np.flatnonzero(stream>=rate)[quota-1]+1 for stream,quota in zip(flags,wanted,strict=True)])
                        assert np.all(needed>=wanted)
                        end,_,_=run(ranks[lane],ready,needed,gaps,11,1,11,2,0,wanted)
                        if rate==0:
                            assert end==run(ranks[lane],ready,wanted,gaps,11,1,11,2,0)[0]
                        saved[lane,rate]=int(end)
                    times.append(saved[lane,rate])
                rows[index].append(times)
        summary=[]
        for rates,times in zip(grid,rows,strict=True):
            array=np.asarray(times); average=array.mean(axis=0); draws=random.integers(repeats,size=(10000,repeats)); totals=array[draws].sum(axis=1)
            summary.append(dict(erasure=rates,steps=times,means=average.tolist(),pct=100*(1-average[0]/average[1]),
                                interval_pct=np.quantile(100*(1-totals[:,0]/totals[:,1]),[.025,.975]).tolist()))
        scenarios[law]=summary
    out=dict(complete=True,multiple=large,replicates=repeats,scenarios=scenarios)
    (base/scale/'gradient_retries.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf-8')
    print(scale,[(row['erasure'],round(row['pct'],3)) for row in scenarios['bottleneck']],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('scale',choices=('smoke','full')); study(parser.parse_args().scale)
