"""Causal execution with explicit message dependencies and local port locks."""

import numpy as np
from numba import njit


def prepare(row):
    jobs = np.asarray(row['hops'],np.int64).reshape(-1,3)
    prerequisites = row['parents']
    offsets = np.cumsum([0]+[len(items) for items in prerequisites],dtype=np.int64)
    sources = np.array([source for items in prerequisites for source in items],np.int64)
    depth = np.zeros(len(jobs),np.int64)
    for node in reversed(range(len(jobs))):
        depth[node] += jobs[node,2]+4
        for source in prerequisites[node]:
            assert source<node
            depth[source] = max(depth[source],depth[node])
    order = np.argsort(-depth,kind='stable')
    return jobs,offsets,sources,order,np.asarray(row['phase'],np.int64)


@njit(cache=True)
def schedule(calendar,jobs,offsets,sources,order,rotation,begin,strategy,log=None):
    size = len(rotation)
    free = np.full(size,begin,np.int64)
    ended = np.full(len(jobs),-1,np.int64)
    launched = np.empty(len(jobs),np.int64)
    framed = strategy in (3,4)
    parallel_cleanup = strategy>=3
    correction = np.zeros(len(jobs),np.int64)
    known = np.full(size,begin,np.int64)
    incoming = np.zeros(size,np.int64)
    tick = begin
    done = 0
    while done<len(jobs):
        earliest = calendar.shape[1]
        for position in range(len(jobs)):
            node = order[position] if strategy>=2 else position
            if ended[node]>=0:
                continue
            origin,destination,controls = jobs[node]
            ready = max(tick,free[origin],free[destination])
            valid = True
            for point in range(offsets[node],offsets[node+1]):
                parent = sources[point]
                if ended[parent]<0:
                    valid = False
                    break
                ready = max(ready,ended[parent])
            if not valid:
                continue
            edge = max(origin,destination)-1
            assert ready<calendar.shape[1]-1
            opportunity = calendar[edge,ready]
            if opportunity>tick:
                earliest = min(earliest,opportunity)
                continue
            assert ready==tick and opportunity==tick
            ended[node] = tick+controls+(2 if framed else 4)
            if framed:
                result = ended[node]
                for point in range(offsets[node],offsets[node+1]):
                    result = max(result,correction[sources[point]])
                correction[node] = result+1
                known[destination] = max(known[destination],result+1)
                if log is not None:
                    log[node,0] = tick
                    log[node,1] = ended[node]
                    log[node,2] = correction[node]
            if parallel_cleanup:
                incoming[destination] += 1
            free[origin] = free[destination] = ended[node]
            launched[done] = node
            done += 1
        if done<len(jobs):
            assert tick<earliest<calendar.shape[1]-1
            tick = earliest
    if parallel_cleanup:
        free = np.maximum(free,known)
        if strategy==3:
            free.fill(free.max())
        free += rotation+incoming
        delivered = np.zeros(len(jobs),np.int64)
        for position in range(len(jobs)-1,-1,-1):
            node = launched[position]
            origin,destination,controls = jobs[node]
            delivered[node] = max(delivered[node],free[destination])+1
            for point in range(offsets[node],offsets[node+1]):
                parent = sources[point]
                assert ended[parent]<=ended[node]-controls-(2 if framed else 4)
                delivered[parent] = max(delivered[parent],delivered[node])
        return int(max(free.max(),delivered.max() if len(jobs) else begin))
    free[:] = free.max()+rotation
    seen = np.zeros(len(jobs),np.bool_)
    for position in range(len(jobs)-1,-1,-1):
        node = launched[position]
        assert not seen[node]
        seen[node] = True
        origin,destination,controls = jobs[node]
        for point in range(offsets[node],offsets[node+1]):
            parent = sources[point]
            assert not seen[parent] and ended[parent]<=ended[node]-controls-4
        finish = max(free[origin],free[destination])+2+controls
        free[origin] = free[destination] = finish
    return int(free.max())
