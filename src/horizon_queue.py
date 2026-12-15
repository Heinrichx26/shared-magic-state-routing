"""Causal gate admission with one pair position per equipped port."""

import numpy as np
from numba import njit


FULL = 0
CONSERVATIVE = 1
SELECTIVE = 2


@njit(cache=True)
def conflict(active, count, committed, pending, risk, lifetime, conservative,
             masks, remaining, offsets, children, layer, marks, visited):
    if pending & risk[1]:
        return True
    size = touched = 0
    for position in range(count):
        node = active[position]
        if committed[node] or conservative:
            layer[size] = node
            size += 1
    begin = 0
    unsafe = False
    for depth in range(1, lifetime+1):
        end = size
        for position in range(begin,end):
            node = layer[position]
            for edge in range(offsets[node],offsets[node+1]):
                child = children[edge]
                if not marks[child]:
                    visited[touched] = child
                    touched += 1
                marks[child] += 1
                if marks[child]==remaining[child]:
                    if masks[child]<0 and risk[depth] & (-masks[child]):
                        unsafe = True
                    layer[size] = child
                    size += 1
        if unsafe or depth==lifetime:
            break
        if depth==1 and not conservative:
            for position in range(count):
                node = active[position]
                if not committed[node]:
                    layer[size] = node
                    size += 1
        begin = end
        if size==begin:
            break
    for position in range(touched):
        marks[visited[position]] = 0
    return unsafe


@njit(cache=True)
def schedule(masks, degrees, offsets, children, width, capacity, installed,
             supply, links, survival, intact, lifetime, rule, routes=None):
    assert lifetime>=1
    ports = survival.shape[1]
    left = degrees.copy()
    active = np.empty(width,np.int32)
    release = np.full(len(masks),-1,np.int32)
    finish = release.copy()
    committed = np.zeros(len(masks),np.bool_)
    layer = np.empty(len(masks),np.int32)
    visited = layer.copy()
    marks = np.zeros(len(masks),np.int32)
    queue = np.empty(len(masks),np.int32)
    ages = np.zeros(ports,np.int32)
    risk = np.zeros(lifetime+1,np.int64)
    count = pending = stock = completed = 0
    for node in range(len(masks)):
        if not left[node]:
            active[count] = node
            count += 1
    for tick in range(len(supply)):
        ready = links[tick]
        for port in range(ports):
            bit = 1<<port
            if not intact[tick] & bit:
                ages[port] = 0
            if ages[port]:
                ready |= bit
        for position in range(count):
            node = active[position]
            if release[node]==-1:
                release[node] = tick
                if masks[node]<0:
                    queue[pending] = node
                    pending += 1
            committed[node] = masks[node]==0
        states = supply[tick]+(survival[tick,stock-1] if stock else 0)
        used = waiting = kept = 0
        for position in range(pending):
            node = queue[position]
            bit = -masks[node]
            if states and ready & bit and not used & bit:
                used |= bit
                committed[node] = True
                states -= 1
            else:
                queue[kept] = node
                kept += 1
                waiting |= bit
        pending = kept
        stock = min(capacity,supply[tick],states)
        risk.fill(0)
        for position in range(count):
            node = active[position]
            need = masks[node]
            if need<=0 or ready & need != need or used & need:
                continue
            trunk = 0
            if routes is not None:
                trunk = -1
                for option in range(routes.shape[1]):
                    path = routes[need,option]
                    if path>=0 and path & ready == path and not path & used:
                        trunk = path
                        break
                if trunk<0:
                    continue
            committed[node] = True
            for port in range(ports):
                bit = 1<<port
                if not need & bit & installed:
                    continue
                if links[tick] & bit:
                    residual = 0 if ages[port] else lifetime
                else:
                    residual = max(ages[port]-1,0)
                for depth in range(1,residual+1):
                    risk[depth] |= bit
            if risk[1] and (rule==FULL or conflict(active,count,committed,waiting,risk,lifetime,
                       rule==CONSERVATIVE,masks,left,offsets,children,layer,marks,visited)):
                committed[node] = False
                for depth in range(1,lifetime+1):
                    risk[depth] &= ~need
            else:
                used |= need | trunk
        for port in range(ports):
            bit = 1<<port
            if not installed & bit:
                continue
            if links[tick] & bit and (ages[port] or not used & bit):
                ages[port] = lifetime
            elif ages[port] and not used & bit:
                ages[port] -= 1
            else:
                ages[port] = 0
        kept = done = 0
        for position in range(count):
            node = active[position]
            if committed[node]:
                assert finish[node]<0
                finish[node] = tick
                layer[done] = node
                done += 1
            else:
                active[kept] = node
                kept += 1
        count = kept
        for position in range(done):
            node = layer[position]
            for edge in range(offsets[node],offsets[node+1]):
                child = children[edge]
                left[child] -= 1
                if not left[child]:
                    point = count
                    assert count<width
                    while point and active[point-1]>child:
                        active[point] = active[point-1]
                        point -= 1
                    active[point] = child
                    count += 1
        completed += done
        if completed==len(masks):
            assert not pending and np.all(finish>=release) and np.all(release>=0)
            return tick+1,release,finish
    raise ValueError('Insufficient input for horizon policy')
