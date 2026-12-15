"""Carry complete forwarding paths across adjacent batches; charge every local operation."""

import numpy as np
from numba import njit

from phase_overlap import finish_block


def identities(record):
    paths = []
    seen = {}
    for key,parents in zip(record['keys'],record['parents'],strict=True):
        path = (key,tuple(paths[parent] for parent in parents))
        occurrence = seen.get(path,0)
        paths.append((path,occurrence))
        seen[path] = occurrence+1
    return paths


def carry(schedule,blocks,capacity,keep,order=False):
    position = 0
    output = []
    for block in blocks:
        pending = []
        remaining = len(block)
        while remaining:
            record,delay = schedule[position]
            position += 1
            remaining -= len(record.record['terms'])
            assert remaining>=0 and record.peak<=capacity
            pending.append((record,delay,identities(record.record) if keep else []))
        if order and len(pending)>1 and all(record.pairs for record,delay,paths in pending):
            waits = [delay for record,delay,paths in pending]
            sets = [set(paths) for record,delay,paths in pending]
            def chain(first):
                used = [first]
                rest = set(range(len(sets)))-{first}
                gain = 0
                while rest:
                    minus,index = min((-len(sets[used[-1]] & sets[item]),item) for item in rest)
                    rest.remove(index)
                    used.append(index)
                    gain -= minus
                return -gain,used
            best = min(chain(first) for first in range(len(sets)))
            original = sum(len(left & right) for left,right in zip(sets,sets[1:]))
            if -best[0]>original:
                pending = [(pending[index][0],delay,pending[index][2]) for index,delay in zip(best[1],waits)]
        previous = set()
        for record,delay,paths in pending:
            cached = np.zeros(record.pairs,np.bool_)
            for index,path in enumerate(paths):
                cached[index] = path in previous
                if cached[index]:
                    assert all(cached[source] for source in record.record['parents'][index])
            previous = set(paths)
            output.append((record,delay,cached))
    assert position==len(schedule)
    return output


@njit(cache=True)
def transmit(calendar,jobs,offsets,sources,order,rotation,local,required,messages,targets,uses,sends,begin,used,cached,early,serial):
    free = np.full(len(rotation),begin,np.int64)
    log = np.full((len(jobs),3),-1,np.int64)
    remaining = len(jobs)
    for node in range(len(jobs)):
        if cached[node]:
            log[node,:] = begin
            remaining -= 1
    tick = begin
    while remaining:
        earliest = calendar.shape[1]
        for node in order:
            if log[node,0]>=0:
                continue
            sender,receiver,controls = jobs[node]
            ready = max(tick,free[sender],free[receiver])
            valid = True
            for point in range(offsets[node],offsets[node+1]):
                parent = sources[point]
                if log[parent,0]<0:
                    valid = False
                    break
                if not cached[parent]:
                    ready = max(ready,log[parent,0]+1 if early else log[parent,1])
            if not valid:
                continue
            edge = max(sender,receiver)-1
            assert ready<calendar.shape[1]-1
            opportunity = calendar[edge,ready]
            if opportunity>tick:
                earliest = min(earliest,opportunity)
                continue
            assert ready==tick and not used[edge,tick] and (tick==0 or not used[edge,tick-1])
            used[edge,tick] = True
            free[sender] = tick+controls+2
            free[receiver] = tick+1 if early else free[sender]
            log[node,0] = tick
            log[node,1] = free[sender]
            known = free[sender]
            for point in range(offsets[node],offsets[node+1]):
                known = max(known,log[sources[point],2])
            log[node,2] = known+1
            remaining -= 1
        if remaining:
            assert tick<earliest<calendar.shape[1]-1
            tick = earliest
    return finish_block(jobs,offsets,sources,rotation,local,required,messages,targets,uses,sends,log,begin,2 if serial else 4,early)[0]
