"""Simulate competing multicast transfers and protected injection service on graphs."""

from collections import deque
import numpy as np
from numba import njit

from phase_service import dedicated,residual


def fabric(size,kind):
    rows = 1<<((size.bit_length()-1)//2)
    columns = size//rows
    assert size==rows*columns and size&(size-1)==0
    edges = []
    for site in range(size):
        if kind=='grid':
            if site%columns:
                edges.append((site-1,site))
            if site>=columns:
                edges.append((site-columns,site))
        else:
            assert kind=='cube'
            for bit in range(size.bit_length()-1):
                if site&(1<<bit):
                    edges.append((site^(1<<bit),site))
    return edges


def paths(work,owner,size,edges,rates):
    width = len(owner)
    neighbors = [[] for site in range(size)]
    for number,(origin,dest) in enumerate(edges):
        neighbors[origin].append((dest,number))
        neighbors[dest].append((origin,number))
    required = [set() for wire in range(width)]
    for first,last,cost in work:
        if first>=0 and last<width:
            required[last].add(owner[first])
    actions = []
    choices = []
    distances = np.zeros(width,np.int64)
    incoming = np.zeros((width,size),np.int64)
    for wire,targets in enumerate(required):
        root = owner[wire]
        depth = {root:0}
        pending = deque([root])
        while pending:
            node = pending.popleft()
            for other,edge in neighbors[node]:
                if other not in depth:
                    depth[other] = depth[node]+1
                    pending.append(other)
        assert len(depth)==size
        def upstream(node):
            return [(other,edge) for other,edge in neighbors[node] if depth[other]==depth[node]-1]
        tree = set(targets)|{root}
        for node in sorted(depth,key=lambda node:(-depth[node],node)):
            if node in tree and node!=root:
                before,link = min(upstream(node),key=lambda pair:(pair[0] not in tree,-rates[pair[1]],pair[0]))
                tree.add(before)
        for node in sorted(tree-{root},key=lambda node:(depth[node],node)):
            candidates = sorted([(other,edge) for other,edge in upstream(node) if other in tree],
                                key=lambda pair:(-rates[pair[1]],pair[0]))
            assert candidates
            actions.append((wire,node,len(choices),len(candidates)))
            choices.extend(candidates)
            distances[wire] = max(distances[wire],depth[node])
            incoming[wire,node] = 1
        assert all(dest==root or incoming[wire,dest] for dest in targets)
    return np.array(actions,np.int64).reshape(-1,4),np.array(choices,np.int64).reshape(-1,2),distances,incoming


def preparation(graph,span):
    actions,choices,distances,incoming = graph
    width = len(distances)
    starts = np.maximum(1,np.arange(width)-span+1)
    offsets = np.cumsum(np.bincount(starts[actions[:,0]],minlength=width),dtype=np.int64)
    counts = np.cumsum(incoming,axis=0)
    peak = max(int((counts[min(width-1,step+span-1)]-counts[step-1]).max()) for step in range(1,width))
    assert peak<=span and offsets[-1]==len(actions)
    return (actions,choices,distances,starts,offsets),peak


def releases(work,owner,solution,span):
    width = len(owner)
    rows = []
    for (first,last,cost),step in zip(work,solution,strict=True):
        assert max(first+1,1,last-span+1 if last<width else 1)<=step<=min(last,width-1)
        site = owner[first] if first>=0 else owner[last]
        rows.append((step,site,first,last,cost))
    rows.sort()
    jobs = np.asarray(rows,np.int64)
    offsets = np.cumsum(np.bincount(jobs[:,0],minlength=width),dtype=np.int64)
    return jobs,offsets


def trace(rates,seed,length,load=.35):
    rng = np.random.default_rng(seed)
    grants = np.zeros((len(rates),length),np.uint8)
    for edge,rate in enumerate(rates):
        arrivals,pairs,alive,states = [rng.random(length)<probability for probability in (load*rate,rate,.95**2,.8)]
        arrivals[-2048:] = False
        expected = dedicated(np.flatnonzero(arrivals),pairs,alive,states)
        offers,actual = residual(arrivals,pairs,alive,states,False,True)
        assert np.array_equal(expected,actual)
        grants[edge] = arrivals.astype(np.uint8)*2+pairs*4+alive*8+states*16
        grants[edge,actual] |= 32
        grants[edge,offers[:-1]==np.arange(length)] |= 1
    return grants


@njit(cache=True)
def audit(trace,through):
    count = 0
    for link in range(len(trace)):
        waiting = 0
        old = False
        for step in range(through):
            sample = trace[link,step]
            waiting += int(bool(sample&2))
            old = old and bool(sample&8)
            fresh = bool(sample&4)
            receive = waiting>0 and bool(sample&16) and (old or fresh)
            assert receive==bool(sample&32)
            if sample&64:
                assert not receive and (old or (fresh and not waiting and not (trace[link,step+1]&2)))
                old = old and fresh
                count += 1
                trace[link,step] = sample^64
            elif receive:
                waiting -= 1
                old = old and fresh
            else:
                old = fresh
    return count


@njit(cache=True)
def execute(trace,owner,size,actions,choices,distances,starts,offsets,jobs,ends,multiple,check):
    width = len(owner)
    ready = np.full((width,size),-1,np.int64)
    known = ready.copy()
    sent = ready.copy()
    for wire in range(width):
        ready[wire,owner[wire]] = 0
        known[wire,owner[wire]] = 0
    used = np.zeros(len(trace),np.int64)
    previous = np.full(len(trace),-2,np.int64)
    changed = 0
    elapsed = 1
    locks = np.zeros((size,len(actions)*3+1),np.int64)
    local = np.empty((size,len(jobs)+1),np.int64)
    length = local.copy()
    for stage in range(1,width):
        tick = elapsed
        free = np.full(size,tick,np.int64)
        active = np.zeros(size,np.int64)
        total = np.zeros(size,np.int64)
        remaining = offsets[stage]-offsets[stage-1]
        while remaining:
            assert tick<trace.shape[1]-2048
            for index in range(offsets[stage-1],offsets[stage]):
                wire,receiver,begin,options = actions[index]
                if ready[wire,receiver]>=0 or free[receiver]>tick:
                    continue
                for option in range(options if multiple else 1):
                    sender,edge = choices[begin+option]
                    if free[sender]>tick or not 0<=ready[wire,sender]<=tick or not (trace[edge,tick]&1):
                        continue
                    assert previous[edge]+1<tick and starts[wire]==stage
                    previous[edge] = tick
                    changed += int(option>0)
                    used[edge] += 1
                    if check:
                        trace[edge,tick] |= 64
                    ready[wire,receiver] = tick+1
                    known[wire,receiver] = max(tick+3,known[wire,sender])+1
                    sent[wire,sender] = tick+3
                    free[sender] = tick+3
                    free[receiver] = tick+1
                    for offset in range(3):
                        locks[sender,active[sender]] = tick+offset
                        active[sender] += 1
                    locks[receiver,active[receiver]] = tick
                    active[receiver] += 1
                    remaining -= 1
                    break
            tick += 1
        finish = max(free.max(),elapsed)
        for index in range(offsets[stage-1],offsets[stage]):
            wire,dest,begin,options = actions[index]
            finish = max(finish,known[wire,dest])
        for index in range(ends[stage-1],ends[stage]):
            step,host,first,last,cost = jobs[index]
            at = elapsed
            if first<0:
                assert host==owner[last]
                at = max(at,sent[last,host])
            elif last<width:
                assert known[last,host]>=0 and host==owner[first]
                at = max(at,known[last,host])
            slot = total[host]
            while slot and local[host,slot-1]>at:
                local[host,slot] = local[host,slot-1]
                length[host,slot] = length[host,slot-1]
                slot -= 1
            local[host,slot] = at
            length[host,slot] = cost
            total[host] += 1
        for host in range(size):
            cursor = 0
            done = elapsed
            for index in range(total[host]):
                done = max(done,local[host,index])
                while cursor<active[host] and locks[host,cursor]<done:
                    cursor += 1
                done += length[host,index]
                while cursor<active[host] and locks[host,cursor]<done:
                    done += 1
                    cursor += 1
            finish = max(finish,done)
        elapsed = finish+1
        if distances[stage]:
            elapsed += distances[stage]+2
    elapsed += (width+size-1)//size
    assert elapsed<trace.shape[1]-2048 and used.sum()==len(actions)
    if check:
        assert audit(trace,elapsed)==len(actions)
    return elapsed,changed,used.max()
