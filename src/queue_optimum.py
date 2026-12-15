"""Exact completion time with release-once injection deadlines on small graphs."""

from functools import lru_cache

import numpy as np

from request_queue import replay
from request_study import supply_trace


def example(seed):
    random = np.random.default_rng(seed)
    masks, parents, previous = [], [], {}
    for layer in range(2):
        for pair in random.permutation(4).reshape(2,2).tolist():
            for wires in ([pair[0]],pair,[pair[1]]):
                parents.append(sorted({previous[wire] for wire in wires if wire in previous}))
                for wire in wires:
                    previous[wire] = len(masks)
                mask = sum(1 << wire for wire in wires)
                masks.append(mask if len(wires)==2 else -mask)
    children = [[node for node,group in enumerate(parents) if parent in group] for parent in range(len(masks))]
    return (np.array(masks,np.int64),np.array(list(map(len,parents)),np.int32),
            np.cumsum([0]+list(map(len,children)),dtype=np.int32),
            np.array([child for group in children for child in group],np.int32),4)


def shortest(graph, capacity, installed, inputs, bound, preserve):
    masks = graph[0].tolist()
    parents = [0]*len(masks)
    for node, start in enumerate(graph[2][:-1]):
        for child in graph[3][start:graph[2][node+1]]:
            parents[child] |= 1 << node
    done = (1 << len(masks))-1

    @lru_cache(None)
    def ready(completed):
        return tuple(node for node,need in enumerate(parents) if completed >> node & 1 == 0 and completed & need == need)

    @lru_cache(None)
    def actions(pending):
        options = [(0,0,0)]
        for node in pending:
            use = abs(masks[node])
            options += [(selected | (1 << node),ports | use,grants+int(masks[node]<0))
                        for selected,ports,grants in options if not ports & use]
        return options

    supply, links, survival, intact = inputs
    initial = tuple(node for node in ready(0) if masks[node]<0)
    states = {(0,0,0,0,initial)}
    expanded = 0
    for tick in range(bound):
        fresh = int(supply[tick])
        new = int(links[tick])
        following = set()
        for completed, bank, stored, other, fifo in states:
            expanded += 1
            stock = fresh + (int(survival[tick,bank-1]) if bank else 0)
            dedicated = fresh + (int(survival[tick,other-1]) if other else 0)
            old = stored & int(intact[tick])
            remaining = []
            claimed = due = 0
            for node in fifo:
                bit = -masks[node]
                if dedicated and new & bit and not claimed & bit:
                    claimed |= bit
                    dedicated -= 1
                    due |= 1 << node
                else:
                    remaining.append(node)
            reserved = min(capacity,fresh,dedicated)
            pending = ready(completed)
            for selected, used, count in actions(pending):
                after = completed | selected
                if used & ~(old | new) or count>stock or due & ~after:
                    continue
                retain = min(capacity,fresh,stock-count)
                if preserve and retain < reserved:
                    continue
                if after==done:
                    return tick+1, expanded
                pairs = installed & new & (old | ~used)
                arrivals = [node for node in ready(after) if node not in pending and masks[node]<0]
                following.add((after,retain,pairs,reserved,tuple(remaining+arrivals)))
        states = following
    raise AssertionError('Online certificate missing from exhaustive search')


def benchmark(full):
    results = []
    for seed in range(16 if full else 2):
        graph = example(74121+seed)
        depth = np.ones(len(graph[0]),int)
        for node,start in enumerate(graph[2][:-1]):
            for child in graph[3][start:graph[2][node+1]]:
                depth[child] = max(depth[child],depth[node]+1)
        for repeat in (0.,.75):
            for draw in range(8 if full else 1):
                stream = supply_trace(4,(.35,.65,.35,.65),repeat,[64658,seed,draw],4096,'independent')
                elapsed = int(replay(*graph,2,1,*stream,3)[0])
                exact, expanded = shortest(graph,2,1,stream,elapsed,False)
                restricted, _ = shortest(graph,2,1,stream,elapsed,True)
                assert depth.max()<=exact<=restricted<=elapsed
                results.append([seed,repeat,draw,elapsed,restricted,exact,expanded])
    for repeat in (0.,.75):
        batch = np.array([row for row in results if row[1]==repeat])
        print('exact',repeat,len(batch),batch[:,3:6].mean(axis=0),
              'mean excess',np.mean(100*(batch[:,3]/batch[:,5]-1)),
              'matches',int(sum(batch[:,3]==batch[:,5])),int(sum(batch[:,4]==batch[:,5])),flush=True)
    return results
