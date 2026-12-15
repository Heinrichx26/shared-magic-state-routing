"""Distributed execution of diagonal blocks, including local work and cleanup."""

from itertools import combinations
from pathlib import Path
import re

import numpy as np

from phase_tree import basis,bits,execute,placement,plan,reduce_column


DATA = Path(__file__).resolve().parents[1]/'data/network'
PUBLIC = ('ising_n26','ising_n34','qft_n18','qft_n29')
ENCODINGS = ('occupation','prefix','fenwick')
FABRICS = ('line','hub','binary')
POLICIES = ('separate','wire','distinct','center','fixed','basis','original')


def reed_muller(variables,order):
    monomials = [sum(1<<item for item in group) for degree in range(order+1)
                 for group in combinations(range(variables),degree)]
    columns = [sum(1<<index for index,term in enumerate(monomials) if term & point==term)
               for point in range(1<<variables)]
    assert len(set(columns))==len(columns)
    return len(monomials),columns


def observable(index,encoding):
    if encoding=='occupation':
        return 1<<index
    if encoding=='prefix':
        return (1<<index) | ((1<<(index-1)) if index else 0)
    boundary = (index+1)&index
    column = 1<<index
    while index>boundary:
        column |= 1<<(index-1)
        index &= index-1
    return column


def density(width,encoding,range_limit):
    columns = [observable(index,encoding) for index in range(width)]
    assert len(set(columns))==width
    return columns+[columns[first]^columns[second] for first,second in combinations(range(width),2)
                    if second-first<=range_limit]


def qasm_blocks(name):
    lines = (DATA/(name+'.qasm')).read_text(encoding='utf-8').splitlines()
    width = int(name.split('_n')[1])
    labels = [1<<index for index in range(width)]
    groups = []
    current = []
    for line in lines:
        wire = [int(index) for index in re.findall(r'q\[(\d+)\]',line)]
        if line.startswith('cx '):
            labels[wire[1]] ^= labels[wire[0]]
        elif line.startswith(('rz(','u1(')):
            current.append(labels[wire[0]])
        else:
            assert labels==[1<<index for index in range(width)]
            if current:
                groups.append(current)
                current = []
    assert not current and groups
    return groups


def tree(size,kind):
    if kind=='line':
        return [-1]+list(range(size-1))
    if kind=='hub':
        return [-1]+[0]*(size-1)
    return [-1]+[(node-1)//2 for node in range(1,size)]


def partition(width,size,draw):
    order = np.arange(width) if draw==0 else np.random.default_rng([17171,width,size,draw]).permutation(width)
    return [sum(1<<int(index) for index in group) for group in np.array_split(order,size)]


def rebalance(local,columns,original,messages,lengths=None):
    options = [[] for column in columns]
    for host,mask in enumerate(local):
        workspace = [1<<wire for wire in bits(mask)]
        for (sender,destination),vectors in messages.items():
            if destination==host:
                workspace.extend(vectors)
        rows = basis(workspace,(1<<len(workspace))-1)
        for index,column in enumerate(columns):
            remainder,labels = reduce_column(column,rows)
            if not remainder:
                length = 1 if lengths is None else lengths[index]
                cost = 2*(labels.bit_count()-1)+length if length else 0
                options[index].append((cost,host))
    initial = [0]*len(local)
    work = [0]*len(local)
    hosts = [0]*len(local)
    for index in sorted(range(len(columns)),key=lambda item:(len(options[item]),-min(options[item])[0],item)):
        for duration,node in options[index]:
            if original[node] & (1<<index):
                initial[node] += duration
        duration,node = min(options[index],key=lambda item:(work[item[1]]+item[0],item[0],item[1]))
        work[node] += duration
        hosts[node] |= 1<<index
    return hosts if max(work)<max(initial) else original


def compile_block(parent,local,columns,record_hops=False,lengths=None):
    assignment,certificate = placement(parent,local,columns)
    distinct,comparison = placement(parent,local,columns,True)
    labels = (1<<len(columns))-1
    candidates = []
    for host in range(len(local)):
        hosts = [labels if node==host else 0 for node in range(len(local))]
        candidates.append((center_cost(parent,local,columns,host),host,hosts))
    _,_,center = min(candidates)
    central = plan(parent,local,columns,center)
    strategies = [(distinct,plan(parent,local,columns,distinct,code)) for code in ('separate','wire','distinct')]
    strategies += [(center,central),(distinct,plan(parent,local,columns,distinct)),
                   (assignment,plan(parent,local,columns,assignment))]
    strategies.append(strategies[-1])
    results = []
    for policy,(hosts,messages) in zip(POLICIES,strategies):
        if policy!='original':
            hosts = rebalance(local,columns,hosts,messages)
            if lengths is not None:
                hosts = rebalance(local,columns,hosts,messages,lengths)
        events,phases = execute(parent,local,columns,hosts,messages)
        loads = [len(messages[node,parent[node]])+len(messages[parent[node],node]) for node in range(1,len(local))]
        if policy in ('basis','distinct'):
            witness = certificate if policy=='basis' else comparison
            assert loads==[sample.bit_count() for sample in witness[1:]]
        incoming = [0]*len(local)
        forwarding = [0]*len(local)
        cleanup = [0]*len(local)
        rotations = [0]*len(local)
        for origin,destination,vector,recipe in events:
            incoming[destination] += 1
            forwarding[origin] += recipe.bit_count()
            cleanup[origin] += recipe.bit_count()
        for host,index,recipe in phases:
            rotations[host] += 2*(recipe.bit_count()-1)+1
        results.append(dict(edges=loads,peak=max(incoming),send=forwarding,erase=cleanup,phase=rotations,
                            up=[len(messages[node,parent[node]]) for node in range(1,len(local))],
                            hosts=[value.bit_count() for value in hosts]))
        if record_hops:
            results[-1]['keys'] = [(origin,destination,vector) for origin,destination,vector,recipe in events]
            predecessors = [[] for mask in local]
            dependencies = []
            for event,(origin,destination,vector,recipe) in enumerate(events):
                offset = local[origin].bit_count()
                dependencies.append([predecessors[origin][index-offset] for index in bits(recipe) if index>=offset])
                predecessors[destination].append(event)
            results[-1]['hops'] = [(origin,destination,recipe.bit_count()) for origin,destination,vector,recipe in events]
            results[-1]['parents'] = dependencies
            results[-1]['terms'] = [(host,index,recipe.bit_count(),[predecessors[host][wire-local[host].bit_count()]
                                    for wire in bits(recipe) if wire>=local[host].bit_count()])
                                   for host,index,recipe in phases]
            results[-1]['targets'] = [[tuple(number for number,(origin,destination,vector,controls) in enumerate(events)
                                              if origin==host and (controls>>wire)&1) for wire in bits(recipe)]
                                        for host,index,recipe in phases]
    assert all(all(left<=right for left,right in zip(results[5]['edges'],record['edges'])) for record in results)
    return results


def time_block(parent,results,random,draws,latency):
    size = len(parent)
    capacity = max(max(row['edges']) for row in results)
    chances = random.permutation(np.resize([.1,.2,.4,.7],size-1))
    waiting = random.geometric(chances[None,:,None],size=(draws,size-1,capacity)).cumsum(axis=2)
    waiting = np.concatenate([np.zeros((draws,size-1,1),int),waiting],axis=2)
    prices = []
    for row in results:
        up = np.asarray(row['up'])
        entire = np.asarray(row['edges'])
        upward = waiting[:,np.arange(size-1),up]+up*latency
        downward = waiting[:,np.arange(size-1),entire]-upward+entire*latency
        edges = upward+downward
        ready = np.zeros((draws,size),int)
        for node in range(size-1,0,-1):
            node_end = ready[:,node]+upward[:,node-1]
            ready[:,parent[node]] = np.maximum(ready[:,parent[node]],node_end)
        for node in range(1,size):
            ready[:,node] = ready[:,parent[node]]+downward[:,node-1]
        transfer = ready.max(axis=1)
        compute = max(row['phase'])
        local = sum(row['send'])+sum(row['erase'])
        release = latency*sum(row['edges'])
        duration = transfer+compute+local+release+2*sum(entire)
        slow = max(work+9*terms for work,terms in zip(row['phase'],row['hosts']))
        prices.append(np.stack([transfer,duration,edges.max(axis=1),
                                10*(transfer+release)+compute+local+2*sum(entire),
                                duration-compute+slow],axis=1))
    return np.stack(prices,axis=1)


def center_cost(parent,local,columns,host):
    from phase_tree import subtrees
    sides = subtrees(parent,local)
    path = set()
    while host:
        path.add(host)
        host = parent[host]
    cost = 0
    for node in range(1,len(local)):
        mask = ~sides[node] if node in path else sides[node]
        vectors = list({column & mask for column in columns})
        cost += len(basis(vectors,(1<<len(vectors))-1))
    return cost
