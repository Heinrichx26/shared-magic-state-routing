"""Budgeted execution with independent segmentation and common link service tapes."""

import argparse
import json
from pathlib import Path

import numpy as np

from phase_network import POLICIES,compile_block,density,partition,reed_muller,tree


OUT = Path(__file__).resolve().parents[1]/'results'


def workloads(full):
    for variables,order in ([(5,2),(6,2),(7,2),(6,3),(7,3)] if full else [(5,2),(6,2)]):
        width,columns = reed_muller(variables,order)
        yield f'RM({order},{variables})',width,columns
    for code in ('occupation','prefix','fenwick'):
        for width in ([16,32] if full else [16]):
            yield code+str(width),width,density(width,code,3)


def intervals(parent,local,columns):
    groups = [columns[start:start+4] for start in range(0,len(columns),4)]
    rows = {}
    for start in range(len(groups)):
        for stop in range(start+1,min(len(groups),start+4)+1):
            rows[start,stop] = compile_block(parent,local,sum(groups[start:stop],[]))
    return rows,len(groups)


def partition_cost(rows,end,policy,capacity):
    paths = {0:(0,0,0,[])}
    for stop in range(1,end+1):
        options = []
        for start in range(max(0,stop-4),stop):
            row = rows[start,stop][policy]
            if start not in paths or row['peak']>capacity:
                continue
            cost,batches,work,previous = paths[start]
            work += max(row['phase'])+sum(row['send'])+sum(row['erase'])
            options.append((cost+sum(row['edges']),batches+1,work,previous+[stop]))
        if options:
            paths[stop] = min(options)
    if end not in paths:
        return None
    return paths[end]


def replay(rows,policy,ends,waiting,latency):
    draws,edges,maximum = waiting.shape
    cursor = np.zeros(edges,int)
    duration = np.zeros((draws,3),int)
    peak = start = 0
    for stop in ends:
        batch = rows[start,stop][policy]
        peak = max(peak,batch['peak'])
        loads = np.array(batch['edges'])
        assert np.all(cursor+loads<maximum)
        service = waiting[:,np.arange(edges),cursor+loads]-waiting[:,np.arange(edges),cursor]
        cursor += loads
        network = service.max(axis=1)
        local = sum(batch['send'])+sum(batch['erase'])+(3+2*latency)*sum(loads)
        rotation = max(batch['phase'])
        slow = max(work+9*terms for work,terms in zip(batch['phase'],batch['hosts']))
        duration[:,0] += network+local+rotation
        duration[:,1] += 10*network+local+rotation
        duration[:,2] += network+local+slow
        start = stop
    return int(peak),int(cursor.sum()),duration.tolist()


def study(full):
    records = []
    for case,(family,width,columns) in enumerate(workloads(full)):
        for size in ([4,8] if full else [4]):
            for topology,kind in enumerate(['line','binary','hub'] if full else ['line','binary']):
                parent = tree(size,kind)
                for draw in range(4 if full else 2):
                    local = partition(width,size,draw)
                    rows,end = intervals(parent,local,columns)
                    random = np.random.default_rng([55901,case,size,topology,draw])
                    rates = random.permutation(np.resize([.1,.2,.4,.7],size-1))
                    attempts = random.geometric(rates[None,:,None],size=(32 if full else 4,size-1,len(columns)*width))
                    waiting = np.pad(attempts.cumsum(axis=2),((0,0),(0,0),(1,0)))
                    for capacity in (8,16):
                        results = []
                        for policy in range(len(POLICIES)):
                            path = partition_cost(rows,end,policy,capacity)
                            if path is None:
                                results.append(None)
                                continue
                            peak,total,duration = replay(rows,policy,path[-1],waiting,1)
                            assert peak<=capacity and total==path[0]
                            results.append(dict(peak=peak,traffic=total,ends=path[-1],time=duration))
                        records.append(dict(family=family,width=width,size=size,kind=kind,draw=draw,
                                            capacity=capacity,terms=len(columns),runs=results))
        print('Completed',family,flush=True)
    report(records)
    return dict(verified=True,policies=POLICIES,clocks=['base','slow_generation','slow_rotation'],records=records)


def report(records):
    for tag in ['RM','occupation','prefix','fenwick']:
        group = [row['runs'] for row in records if row['family'].startswith(tag)]
        print(tag,'n',len(group),'available',np.sum([[item is not None for item in row] for row in group],0))
        for field in ['traffic','time']:
            values = np.array([[np.nan if item is None else (item[field] if field=='traffic' else np.mean(item[field],0)[0])
                                for item in row] for row in group])
            print(field,np.round(100*np.nanmean(1-values[:,5:6]/values,0),1))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_memory_smoke.json').read_bytes())['verified']
    data = study(mode=='full')
    (OUT/f'phase_memory_{mode}.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
