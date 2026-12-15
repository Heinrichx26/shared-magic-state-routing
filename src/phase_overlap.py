"""Release local parity work from measured dependencies without delaying transfers."""

import numpy as np
from numba import njit

from phase_dispatch import prepare,schedule


LABELS = ('reserved','discard','retained','direct','overlap')


def instructions(row,angles=None):
    graph = prepare(row)
    terms = row['terms']
    local = np.asarray([(host,count,1 if angles is None else angles[index])
                        for host,index,count,parents in terms],np.int64).reshape(-1,3)
    required = np.cumsum([0]+[len(term[-1]) for term in terms],dtype=np.int64)
    messages = np.asarray([parent for term in terms for parent in term[-1]],np.int64)
    targets = np.cumsum([0]+[len(options) for options in row['targets']],dtype=np.int64)
    uses = np.cumsum([0]+[len(option) for options in row['targets'] for option in options],dtype=np.int64)
    sends = np.asarray([job for options in row['targets'] for option in options for job in option],np.int64)
    rebuilt = np.zeros(len(graph[-1]),np.int64)
    for host,count,length in local:
        if length:
            rebuilt[host] += 2*(count-1)+length
    if angles is None:
        assert np.array_equal(rebuilt,graph[-1])
    return (*graph[:-1],rebuilt,local,required,messages,targets,uses,sends)


@njit(cache=True)
def finish_block(jobs,offsets,sources,rotation,local,required,messages,targets,uses,sends,log,start,rule,early=False):
    size = len(rotation)
    last = np.full(size,start,np.int64)
    known = last.copy()
    incoming = np.zeros(size,np.int64)
    sequence = np.argsort(log[:,0])
    for node in sequence:
        sender,receiver,controls = jobs[node]
        if log[node,0]==log[node,1]:
            assert log[node,0]==start
            incoming[receiver] += 1
            continue
        assert log[node,0]>=max(last[sender],last[receiver])
        last[sender] = log[node,1]
        last[receiver] = log[node,0]+1 if early else log[node,1]
        known[receiver] = max(known[receiver],log[node,2])
        incoming[receiver] += 1
    horizon = np.maximum(last,known)
    work = np.zeros(size,np.int64)
    releases = np.full(len(local),start,np.int64)
    remaining = np.empty(len(local),np.int64)
    for index in range(len(local)):
        host,count,length = local[index]
        for edge in range(required[index],required[index+1]):
            releases[index] = max(releases[index],log[messages[edge],2])
        assert targets[index+1]-targets[index]==count
        if count>1 or length>1:
            earliest = horizon[host]
            for target in range(targets[index],targets[index+1]):
                available = start
                for point in range(uses[target],uses[target+1]):
                    job = sends[point]
                    assert jobs[job,0]==host
                    available = max(available,log[job,1])
                earliest = min(earliest,available)
            releases[index] = max(releases[index],earliest)
        assert releases[index]<=horizon[host]
        remaining[index] = 2*(count-1)+length if length else 0
        work[host] += remaining[index]
    assert np.array_equal(work,rotation)
    completed = horizon+work
    saved = 0
    if rule>=3:
        for host in range(size):
            active = -1
            cursor = 0
            for tick in range(start,horizon[host]):
                while cursor<len(sequence):
                    job = sequence[cursor]
                    end = log[job,1]
                    if early and jobs[job,1]==host:
                        end = min(end,log[job,0]+1)
                    if end>tick and (jobs[job,0]==host or jobs[job,1]==host):
                        break
                    cursor += 1
                if cursor<len(sequence) and log[sequence[cursor],0]<=tick:
                    continue
                if active<0:
                    for index in range(len(local)):
                        node,count,length = local[index]
                        if node!=host or releases[index]>tick or remaining[index]==0:
                            continue
                        if remaining[index]>1 and rule==3:
                            continue
                        if active<0 or remaining[index]>remaining[active]:
                            active = index
                    if active<0:
                        continue
                remaining[active] -= 1
                completed[host] -= 1
                if remaining[active]==0:
                    active = -1
            assert horizon[host]<=completed[host]<=horizon[host]+work[host]
            saved += horizon[host]+work[host]-completed[host]
    completed += incoming
    returned = np.zeros(len(jobs),np.int64)
    for point in range(len(sequence)-1,-1,-1):
        node = point
        receiver = jobs[node,1]
        returned[node] = max(returned[node],completed[receiver])+1
        for edge in range(offsets[node],offsets[node+1]):
            parent = sources[edge]
            assert parent<node and (log[parent,1]<=log[node,0] or (early and log[parent,0]<log[node,0]))
            returned[parent] = max(returned[parent],returned[node])
    return max(completed.max(),returned.max() if len(jobs) else start),saved


@njit(cache=True)
def run_block(calendar,jobs,offsets,sources,order,rotation,local,required,messages,targets,uses,sends,start,rule,used):
    log = np.empty((len(jobs),3),np.int64)
    original = schedule(calendar,jobs,offsets,sources,order,rotation,start,4,log)
    for node in range(len(jobs)):
        edge = max(jobs[node,0],jobs[node,1])-1
        tick = log[node,0]
        assert calendar[edge,tick]==tick and not used[edge,tick]
        assert tick==0 or not used[edge,tick-1]
        used[edge,tick] = True
    elapsed,saved = finish_block(jobs,offsets,sources,rotation,local,required,messages,targets,uses,sends,log,start,rule)
    if rule<=2:
        assert elapsed==original
    else:
        assert elapsed<=original
    return elapsed,saved


@njit(cache=True)
def replay_edge(arrivals,generation,retention,states,used,reference,through,discard):
    old = False
    cursor = waiting = served = 0
    for tick in range(through):
        old = old and retention[tick]
        fresh = generation[tick]
        waiting += int(arrivals[tick])
        if waiting and states[tick] and (old or fresh):
            assert reference[cursor]==tick and not used[tick]
            cursor += 1
            waiting -= 1
            old = old and fresh
        elif used[tick]:
            assert old or (fresh and not waiting and not arrivals[tick+1])
            old = old and fresh
            served += 1
        else:
            old = fresh and (not discard or old or waiting>0 or arrivals[tick+1])
    assert cursor==np.searchsorted(reference,through)
    return cursor,served
