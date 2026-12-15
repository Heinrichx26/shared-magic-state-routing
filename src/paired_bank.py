"""Test full pairing of the resources available to the switch and its dedicated queue."""

import argparse
import json

from numba import njit
import numpy as np

from fixed_arrivals import workload as fixed_jobs
from frontier import circuit, remap
from replay import OUT
from request_queue import BUFFERED, EXACT, FIFO, FIRST, LOOKAHEAD, replay
from request_study import supply_trace


@njit(cache=True)
def oracle(masks, release, capacity, installed, supply, links, survival, intact, lifetime=1, duplicate=None):
    ports = survival.shape[1]
    expiry = np.full(ports,-1,np.int64)
    heads = np.full(ports,-1,np.int32)
    last = heads.copy()
    successor = np.full(len(masks),-1,np.int32)
    result = successor.copy()
    ordered = np.argsort(release,kind='mergesort')
    cursor = retained = pending = 0
    for tick in range(len(supply)):
        while cursor < len(ordered) and release[ordered[cursor]]==tick:
            node = ordered[cursor]
            cursor += 1
            if masks[node]>=0:
                continue
            port = 0
            while 1<<port != -masks[node]:
                port += 1
            if heads[port]<0:
                heads[port] = node
            else:
                successor[last[port]] = node
            last[port] = node
            pending += 1
        stock = supply[tick]+(survival[tick,retained-1] if retained else 0)
        ready = np.zeros(ports,np.bool_)
        for port in range(ports):
            if not intact[tick] & (1<<port):
                expiry[port] = -1
            ready[port] = expiry[port]>=tick or bool(links[tick] & (1<<port))
        while stock>0:
            first = -1
            for port in range(ports):
                node = heads[port]
                if node<0 or not ready[port]:
                    continue
                if first<0 or (release[node],node)<(release[heads[first]],heads[first]):
                    first = port
            if first<0:
                break
            served = heads[first]
            result[served] = tick
            pending -= 1
            stock -= 1
            heads[first] = successor[served]
            ready[first] = False
            renewed = expiry[first]>=tick and (links[tick] & (1<<first))!=0
            if duplicate is not None and duplicate[tick] & (1<<first):
                renewed = True
            expiry[first] = tick+lifetime if renewed else -1
        for port in range(ports):
            if ready[port] and (installed & links[tick]) & (1<<port):
                expiry[port] = tick+lifetime
        retained = min(capacity,supply[tick],stock)
        if cursor==len(ordered) and pending==0:
            return result
    raise ValueError('Insufficient input for independent queue')


def compare(graph, capacity, mask, inputs, fixed=False):
    indices = graph[0]<0
    due = None
    values = []
    for policy in (0,1,FIFO,BUFFERED,LOOKAHEAD,FIRST,EXACT):
        slots,start,finish,reference,_ = replay(*graph,capacity,mask,*inputs,policy)
        target = oracle(graph[0],start,capacity,mask,*inputs)
        if policy>=BUFFERED:
            assert np.array_equal(reference,target)
        if policy in (BUFFERED,LOOKAHEAD,EXACT):
            assert np.array_equal(finish[indices],target[indices])
        if due is not None and fixed:
            assert np.array_equal(due,target)
        due = target
        difference = (finish-target)[indices]
        waits = (finish-start)[indices]+1
        values.append([int(slots),int((difference>0).sum()),int((difference<0).sum()),int(waits.sum()),
                       int((target[indices]-start[indices]+1).sum()),int(waits.max())])
    assert values[3][1]==values[4][1]==0
    return values


def summarize(rows):
    counts = sum(row['count'] for row in rows)
    values = np.array([row['values'] for row in rows])
    across = 100*values[:,:,1].sum(axis=0)/counts
    time = 100*(values[:,:,0]/values[:,0:1,0]-1).mean(axis=0)
    change = 100*(1-values[:,6:7,0]/values[:,:,0]).mean(axis=0)
    print(len(rows), counts, 'late',across.round(4),'overhead',time.round(4),'reuse',change.round(4),
          'early',values[:,4,2].sum(),'delayed runs',(values[:,:,1]>0).sum(axis=0),flush=True)


def evaluate(mode):
    full = mode=='full'
    inputs = json.loads((OUT/f'frontier_{mode}.json').read_bytes())['records']
    designs = json.loads((OUT/f'validation_{mode}.json').read_bytes())['records']
    rows = []
    for layout,design in zip(inputs,designs,strict=True):
        name,ports,trial,repeat = (layout[key] for key in ('name','ports','trial','repeat'))
        assert all(design[key]==layout[key] for key in ('name','ports','trial','repeat'))
        graph,operations = circuit(name)[:2]
        label = design['selected']['critical']
        if label in design['paths']:
            groups,mask = design['paths'][label]
        else:
            plan = layout['methods'][label]
            groups,mask = plan['groups'],plan['mask']
        mapped = remap(graph,operations,groups)
        capacity = ports-2*mask.bit_count()
        for law in ('independent','branches'):
            for draw in range(8 if full else 1):
                length = 16384
                while True:
                    try:
                        stream = supply_trace(ports,layout['rates'],repeat,[178301,ports,trial,draw],length,law)
                        values = compare(mapped,capacity,mask,stream)
                        break
                    except ValueError as error:
                        if 'Insufficient input' not in str(error) or length>=1048576:
                            raise
                        length *= 2
                rows.append(dict(name=name,ports=ports,trial=trial,draw=draw,repeat=repeat,law=law,
                                 count=int((mapped[0]<0).sum()),values=values))
        if len(rows)%256==0:
            print('Complete',len(rows),flush=True)
    fixed = []
    for trial in range(64 if full else 2):
        for share in (0.,.1,.2,.3,.4):
            graph,indices,arrivals = fixed_jobs(8,256,share,trial,128)
            assert len(indices)==256 and len(arrivals)==384
            for repeat in (0.,.75):
                stream = supply_trace(8,(.5,)*8,repeat,[16,trial],8192,'independent')
                values = compare(graph,2,7,stream,True)
                fixed.append(dict(trial=trial,share=share,repeat=repeat,count=256,values=values))
    for group in (rows,fixed):
        summarize(group)
    return dict(verified=True,labels=['gate','aggregate','priority_fifo','reserve','release','injections_first','conditional'],
                fields=['slots','late','early','wait','reference_wait','maximum'],records=rows,fixed=fixed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'paired_bank_smoke.json').read_bytes())['verified']
    result = evaluate(mode)
    (OUT/f'paired_bank_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf-8')
