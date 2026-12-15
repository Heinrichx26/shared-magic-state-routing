"""Plan register-limited batches and price forwarding an extra binary parity."""

from collections import defaultdict
from dataclasses import dataclass

from phase_network import compile_block,rebalance
from phase_tree import basis,bits,execute,placement,plan,reduce_column
from phase_overlap import instructions


@dataclass
class Batch:
    record: dict
    program: tuple
    peak: int
    pairs: int
    load: int
    gain: int = 0
    unlocked: int = 0


def batch(record,lengths):
    program = instructions(record,lengths)
    return Batch(record,program,record['peak'],len(record['hops']),int(program[4].max()))


def quotient(vector,rows):
    for pivot in sorted(rows,reverse=True):
        if vector>>pivot&1:
            vector ^= rows[pivot][0]
    return vector


def augmented_record(parent,local,columns,hosts,messages):
    events,terms = execute(parent,local,columns,hosts,messages)
    incoming = [[] for mask in local]
    jobs,parents,rotations,targets = [],[],[],[]
    def dependencies(host,recipe):
        width = local[host].bit_count()
        return [incoming[host][index-width] for index in bits(recipe) if index>=width]
    for index,(sender,receiver,value,recipe) in enumerate(events):
        jobs.append((sender,receiver,recipe.bit_count()))
        parents.append(dependencies(sender,recipe))
        incoming[receiver].append(index)
    phase = [0]*len(parent)
    for host,index,recipe in terms:
        rotations.append((host,index,recipe.bit_count(),dependencies(host,recipe)))
        phase[host] += 2*recipe.bit_count()-1
        targets.append([tuple(number for number,(origin,destination,vector,controls) in enumerate(events)
                              if origin==host and controls>>wire&1) for wire in bits(recipe)])
    return dict(hops=jobs,parents=parents,terms=rotations,targets=targets,phase=phase,peak=max(map(len,incoming)),
                keys=[(sender,receiver,value) for sender,receiver,value,recipe in events],
                edges=[len(messages[node,parent[node]])+len(messages[parent[node],node]) for node in range(1,len(parent))])


def offers(parent,local,columns,lengths,capacity,original):
    if original.pairs==0 or len(columns)<3:
        return None
    assignment,_ = placement(parent,local,columns)
    sent = plan(parent,local,columns,assignment)
    hosts = [0]*len(parent)
    for site,index,count,dependencies in original.record['terms']:
        hosts[site] |= 1<<index
    work = original.program[4]
    vectors = [[1<<index for index in bits(mask)] for mask in local]
    for (sender,receiver),values in sent.items():
        vectors[receiver].extend(values)
    options = []
    for receiver,subset in enumerate(vectors):
        if len(subset)-local[receiver].bit_count()>=capacity or work[receiver]>=original.load:
            continue
        rows = basis(subset,(1<<len(subset))-1)
        groups = defaultdict(list)
        for index,column in enumerate(columns):
            residual = quotient(column,rows)
            if residual:
                groups[residual].append(index)
        for sender,dest in sent:
            if dest!=receiver:
                continue
            local_vectors = [1<<wire for wire in bits(local[sender])]
            projected = [quotient(value,rows) for value in local_vectors]
            span = basis(projected,(1<<len(projected))-1)
            for residual,indices in groups.items():
                remainder,recipe = reduce_column(residual,span)
                if remainder:
                    continue
                extra = sum(local_vectors[index] for index in bits(recipe))
                assert quotient(extra,rows)==residual
                benefit = sum(lengths[index] for index in indices)
                options.append((-min(benefit,original.load-int(work[receiver])),extra.bit_count(),sender,receiver,extra,len(indices)))
    best = None
    for score,count,sender,receiver,extra,unlocked in sorted(options)[:8]:
        changed = dict(sent)
        changed[sender,receiver] = sent[sender,receiver]+[extra]
        moved = rebalance(local,columns,hosts,changed,lengths)
        if moved==hosts:
            continue
        candidate = batch(augmented_record(parent,local,columns,moved,changed),lengths)
        assert candidate.peak<=capacity and candidate.pairs==original.pairs+1
        assert all(after==before+int(edge==max(sender,receiver)) for edge,(after,before) in
                   enumerate(zip(candidate.record['edges'],original.record['edges']),1))
        candidate.gain = original.load-candidate.load
        candidate.unlocked = unlocked
        if candidate.gain>0 and (best is None or candidate.load<best.load):
            best = candidate
    return best


def partitioned(parent,local,blocks,words,gaps,capacity,cache,with_extra=True):
    width = max(mask.bit_count() for mask in local)
    def compile_range(columns,lengths):
        key = (tuple(columns),tuple(lengths))
        if key not in cache:
            raw = compile_block(parent,local,columns,True,lengths)[:6]
            cache[key] = [batch(record,lengths) for record in raw]
        return cache[key]
    def visit(columns,lengths,policy):
        if len(columns)<=192:
            record = compile_range(columns,lengths)[policy]
            if record.peak<=capacity:
                return [(record,columns,lengths)]
        assert len(columns)>1
        split = len(columns)//2
        return visit(columns[:split],lengths[:split],policy)+visit(columns[split:],lengths[split:],policy)
    plans = []
    candidates = []
    for policy in range(6):
        schedule = []
        for block,lengths,gap in zip(blocks,words,gaps[1:],strict=True):
            batches = visit(block,lengths,policy)
            assert [column for record,subset,prices in batches for column in subset]==block
            for ordinal,(record,subset,prices) in enumerate(batches):
                delay = (width if record.pairs else 0)+(gap if ordinal==len(batches)-1 else 0)
                if policy==5 and with_extra:
                    offer = offers(parent,local,subset,prices,capacity,record)
                    if offer:
                        candidates.append((-offer.gain,len(schedule),offer))
                schedule.append((record,delay))
        plans.append(schedule)
    total = sum(record.pairs for record,delay in plans[5])
    for percent in (5,10,25):
        schedule = list(plans[5])
        for score,index,offer in sorted(candidates)[:total*percent//100]:
            schedule[index] = (offer,schedule[index][1])
        assert sum(record.pairs for record,delay in schedule)<=total*(100+percent)//100
        plans.append(schedule)
    return plans
