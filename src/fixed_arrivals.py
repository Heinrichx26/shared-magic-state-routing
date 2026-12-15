"""Hold job identities, arrival slots and reference completions fixed across policies."""

import argparse
import json

import numpy as np

from replay import OUT
from request_queue import POLICIES, replay
from request_study import supply_trace


def workload(ports, count, concentration, trial, horizon):
    random = np.random.default_rng([369951,ports,trial])
    slots = np.sort(random.integers(horizon,size=count))
    modules = random.integers(ports,size=count)
    modules[random.random(count)<concentration] = 0
    gates = [sum(1<<int(port) for port in random.choice(ports,2,replace=False)) for tick in range(horizon)]
    releases = np.r_[slots,np.arange(horizon)]
    clock = horizon-1
    masks = np.r_[np.zeros(clock,np.int64),-(1 << modules),gates].astype(np.int64)
    children = [[] for entry in masks]
    for node in range(1,clock):
        children[node-1].append(node)
    for index, tick in enumerate(releases):
        if tick:
            children[tick-1].append(clock+index)
    indegree = np.r_[np.arange(clock)>0,releases>0].astype(np.int32)
    graph = masks,indegree,np.cumsum([0]+list(map(len,children)),dtype=np.int32),np.array(
        [child for group in children for child in group],np.int32),len(masks)
    return graph,clock+np.arange(count),releases


def evaluate(full):
    ports, horizon, count = 8,128,256
    records = []
    for trial in range(64 if full else 2):
        for concentration in (0.,.1,.2,.3,.4):
            graph,ids,expected = workload(ports,count,concentration,trial,horizon)
            for repeat in (0.,.75):
                inputs = supply_trace(ports,(.5,)*ports,repeat,[16,trial],8192,'independent')
                outputs = [replay(*graph,2,7,*inputs,policy) for policy in range(len(POLICIES))]
                target = outputs[0][3][ids]
                values = []
                for elapsed,release,completed,dedicated,early in outputs:
                    assert np.array_equal(release[horizon-1:],expected)
                    assert np.array_equal(dedicated[ids],target)
                    waits = completed[ids]-release[ids]+1
                    delta = completed[ids]-target
                    assert int((delta<0).sum())==early
                    values.append([int(elapsed),int((delta>0).sum()),int(early),int(waits.sum()),
                                   int(waits.max()),int(np.maximum(0,delta).sum()),int(np.maximum(0,-delta).sum())])
                baseline = int((target-expected[:count]+1).sum())
                assert all(row[3]==baseline+row[5]-row[6] for row in values)
                records.append(dict(trial=trial,concentration=concentration,repeat=repeat,baseline=baseline,values=values))
    for concentration in sorted({row['concentration'] for row in records}):
        batch = [row for row in records if row['concentration']==concentration]
        values = np.array([row['values'] for row in batch])
        print(concentration,'late %',(100*values[:,:,1].mean(0)/count).round(2),'early %',
              round(100*values[:,3,2].mean()/count,2),'mean waits',(values[:,:,3].mean(0)/count).round(2),
              'saving %',round(100*(1-values[:,3,3].sum()/sum(row['baseline'] for row in batch)),3),flush=True)
    return dict(verified=True,policies=POLICIES,horizon=horizon,requests=count,records=records)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    stage = parser.parse_args().mode
    if stage=='full':
        assert json.loads((OUT/'fixed_arrivals_smoke.json').read_bytes())['verified']
    result = evaluate(stage=='full')
    (OUT/f'fixed_arrivals_{stage}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
