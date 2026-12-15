"""Place commuting rotations using the incremental traffic of each directed cut."""

from phase_budget import augmented_record,batch
from phase_network import rebalance
from phase_tree import bits,plan,reduce_column,subtrees


def residuals(values,side,mode):
    if mode=='wire':
        return tuple(1<<wire for wire in bits(side) if 1<<wire not in values)
    if mode=='distinct':
        return () if side in values else (side,)
    remainder,_ = reduce_column(side,values)
    return (remainder,) if remainder else ()


def pack(parent,local,columns,lengths,capacity,mode,parallel=False):
    sides = subtrees(parent,local)
    nodes = range(len(local))
    destinations = []
    for host in nodes:
        route = set()
        point = host
        while point:
            route.add(point)
            point = parent[point]
        destinations.append([(parent[edge],edge,sides[0]^sides[edge]) if edge in route else
                             (edge,parent[edge],sides[edge]) for edge in range(1,len(parent))])
    groups = []
    order = sorted(range(len(columns)),key=lambda index:(-columns[index].bit_count(),-lengths[index],index))
    for index in order:
        choice = None
        mask = columns[index]
        cost = lengths[index]+2*(mask.bit_count()-1) if lengths[index] else 0
        empty = ({},[0]*len(local),[0]*len(local),[])
        for number,(span,occupancy,loads,terms) in enumerate(groups+[empty]):
            if len(terms)>=192:
                continue
            for host,route in enumerate(destinations):
                additions = []
                occupied = occupancy.copy()
                for sender,receiver,component in route:
                    part = component & mask
                    if part:
                        for value in residuals(span.get((sender,receiver),{}),part,mode):
                            additions.append((sender,receiver,value))
                            occupied[receiver] += 1
                if max(occupied)>capacity:
                    continue
                peak = max(max(loads),loads[host]+cost)
                extra = peak-max(loads)
                price = 3*len(additions)+extra if parallel else len(additions)
                score = (price,len(additions),extra,number,loads[host],host)
                if choice is None or score<choice[0]:
                    choice = score,number,host,additions
        assert choice is not None
        score,number,host,additions = choice
        if number==len(groups):
            groups.append(empty)
        span,occupancy,loads,terms = groups[number]
        for sender,receiver,value in additions:
            storage = span.setdefault((sender,receiver),{})
            if mode=='basis':
                pivot = value.bit_length()-1
                assert pivot not in storage
                storage[pivot] = (value,0)
            else:
                storage[value] = True
            occupancy[receiver] += 1
        loads[host] += cost
        terms.append((index,host))
    assert sorted(index for group in groups for index,host in group[-1])==list(range(len(columns)))
    return groups


def realize(parent,local,columns,lengths,capacity,groups,mode,audit=True):
    output = []
    for span,occupancy,loads,terms in groups:
        pieces = [columns[index] for index,host in terms]
        costs = [lengths[index] for index,host in terms]
        assigned = [0]*len(local)
        for item,(index,host) in enumerate(terms):
            assigned[host] |= 1<<item
        messages = plan(parent,local,pieces,assigned,mode)
        if audit:
            assert all(len(values)==len(span.get(direction,{})) for direction,values in messages.items())
        hosts = rebalance(local,pieces,assigned,messages,costs)
        record = augmented_record(parent,local,pieces,hosts,messages)
        assert record['peak']<=capacity
        if audit:
            assert record['peak']==max(occupancy)
        output.append(batch(record,costs))
    return output


def packed_plans(parent,local,blocks,words,gaps,capacity):
    width = max(mask.bit_count() for mask in local)
    schedules = [[] for _ in range(5)]
    for columns,lengths,gap in zip(blocks,words,gaps[1:],strict=True):
        for position,(mode,parallel) in enumerate([('wire',False),('distinct',False),('basis',False),('basis',True),('basis',False)]):
            if position==4:
                groups = fixed
            else:
                groups = pack(parent,local,columns,lengths,capacity,mode,parallel)
            if position==1:
                fixed = groups
            batches = realize(parent,local,columns,lengths,capacity,groups,mode,position!=4)
            for item,record in enumerate(batches):
                wait = (width if record.pairs else 0)+(gap if item==len(batches)-1 else 0)
                schedules[position].append((record,wait))
    return schedules
