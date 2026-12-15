"""Compile diagonal parity rotations into coherent messages on a rooted tree."""

from collections import deque


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def reduce_column(column,rows):
    coordinates = 0
    while column:
        pivot = column.bit_length()-1
        if pivot not in rows:
            break
        vector,labels = rows[pivot]
        column ^= vector
        coordinates ^= labels
    return column,coordinates


def basis(columns,indices):
    rows = {}
    for item in bits(indices):
        remainder,labels = reduce_column(columns[item],rows)
        if remainder:
            rows[remainder.bit_length()-1] = remainder,labels^(1<<item)
    return rows


def different(values):
    labels = {}
    return [labels.setdefault(value,1<<len(labels)) if value else 0 for value in values]


def cut(columns,side,distinct=False):
    left = [column & side for column in columns]
    right = [column & ~side for column in columns]
    if distinct:
        left,right = different(left),different(right)
    universe = (1<<len(columns))-1
    common = 0
    while True:
        roots = 0
        sinks = 0
        arcs = [0]*len(columns)
        source = basis(left,common)
        target = basis(right,common)
        assert len(source)==len(target)==common.bit_count()
        for item in bits(universe ^ common):
            remainder,exchange = reduce_column(left[item],source)
            if remainder:
                roots |= 1<<item
            else:
                for other in bits(exchange):
                    arcs[other] |= 1<<item
            remainder,exchange = reduce_column(right[item],target)
            if remainder:
                sinks |= 1<<item
            else:
                arcs[item] = exchange
        reached = roots
        todo = deque(bits(roots))
        parent = {}
        while todo:
            current = todo.popleft()
            if sinks & (1<<current):
                while True:
                    common ^= 1<<current
                    if current not in parent:
                        break
                    current = parent[current]
                break
            new = arcs[current] & ~reached
            reached |= new
            for other in bits(new):
                parent[other] = current
                todo.append(other)
        else:
            assert len(basis(left,universe^reached))+len(basis(right,reached))==common.bit_count()
            return reached,common


def subtrees(parent,local):
    size = len(parent)
    assert len(local)==size and parent[0]==-1
    masks = list(local)
    for node in range(size-1,0,-1):
        owner = parent[node]
        assert 0<=owner<node and not masks[owner] & masks[node]
        masks[owner] |= masks[node]
    return masks


def placement(parent,local,columns,distinct=False):
    sides = subtrees(parent,local)
    universe = (1<<len(columns))-1
    assign = [universe]+[0]*(len(parent)-1)
    witnesses = [0]*len(parent)
    for node in range(1,len(parent)):
        inside,witnesses[node] = cut(columns,sides[node],distinct)
        assert inside & ~assign[parent[node]]==0
        assign[parent[node]] ^= inside
        assign[node] = inside
    return assign,witnesses


def plan(parent,local,columns,assign,encoding='basis'):
    sides = subtrees(parent,local)
    subtree = list(assign)
    for node in range(len(parent)-1,0,-1):
        assert not subtree[parent[node]] & subtree[node]
        subtree[parent[node]] |= subtree[node]
    universe = (1<<len(columns))-1
    assert subtree[0]==universe
    sent = {}
    for node in range(1,len(parent)):
        owner = parent[node]
        for origin,dest,mask,needed in ((node,owner,sides[node],universe^subtree[node]),
                                        (owner,node,sides[0]^sides[node],subtree[node])):
            restricted = [column & mask for column in columns]
            messages = [restricted[item] for item in bits(needed) if restricted[item]]
            if encoding=='basis':
                messages = sorted(set(messages),key=lambda vector:(vector.bit_count(),vector))
                independent = basis(messages,(1<<len(messages))-1)
                pivots = sorted(labels.bit_length()-1 for vector,labels in independent.values())
                messages = [messages[index] for index in pivots]
            elif encoding=='distinct':
                messages = list(dict.fromkeys(messages))
            elif encoding=='wire':
                support = 0
                for column in messages:
                    support |= column
                messages = [1<<wire for wire in bits(support)]
            else:
                assert encoding=='separate'
            sent[origin,dest] = messages
    return sent


def execute(parent,local,columns,assign,sent):
    size = len(local)
    available = [[1<<wire for wire in bits(mask)] for mask in local]
    events = []
    directions = [(node,parent[node]) for node in range(size-1,0,-1)]
    for origin,dest in directions+[(dest,origin) for origin,dest in reversed(directions)]:
        incoming = available[origin]
        rows = basis(incoming,(1<<len(incoming))-1)
        for vector in sent[origin,dest]:
            remainder,recipe = reduce_column(vector,rows)
            assert not remainder and recipe
            check = 0
            for index in bits(recipe):
                check ^= incoming[index]
            assert check==vector
            available[dest].append(check)
            events.append((origin,dest,vector,recipe))
    phases = []
    for host,terms in enumerate(assign):
        incoming = available[host]
        rows = basis(incoming,(1<<len(incoming))-1)
        for index in bits(terms):
            remainder,recipe = reduce_column(columns[index],rows)
            assert not remainder and recipe
            check = 0
            for target in bits(recipe):
                check ^= incoming[target]
            assert check==columns[index]
            phases.append((host,index,recipe))
    assert sorted(index for host,index,recipe in phases)==list(range(len(columns)))
    return events,phases
