"""Select which remote control registers to keep under time-varying capacities."""

from collections import defaultdict
from heapq import heappop,heappush
from itertools import product
import re

import numpy as np

from phase_inputs import BOOLEAN,boolean_clock
from phase_network import DATA,PUBLIC


def changed_inputs(name,local,blocks):
    changes = []
    if name in BOOLEAN:
        extracted,words,gaps = boolean_clock(name,local,changes)
        assert blocks==extracted
    elif name in PUBLIC:
        changed = 0
        active = False
        for line in (DATA/(name+'.qasm')).read_text(encoding='utf8').splitlines():
            if line.startswith(('cx ','rz(','u1(')):
                if not active:
                    changes.append(changed)
                    changed = 0
                active = True
            else:
                active = False
                if line.startswith(('h ','measure ')):
                    changed |= 1<<int(re.search(r'q\[(\d+)\]',line)[1])
                else:
                    assert not line.strip() or line.startswith(('qreg','creg','include','OPENQASM','barrier','//'))
    else:
        changes = [0]
    assert len(changes)==len(blocks)
    return changes


def select(capacities,requests):
    starts = defaultdict(list)
    for index,(left,right) in enumerate(requests):
        assert 0<=left<right<len(capacities)
        if right>left+1:
            starts[left+1].append(index)
    rejected = set()
    ends = [0]*len(capacities)
    latest = []
    active = 0
    for position,limit in enumerate(capacities):
        assert limit>=0
        active -= ends[position]
        for index in starts[position]:
            right = requests[index][1]
            ends[right] += 1
            active += 1
            heappush(latest,(-right,-index))
        while active>limit:
            negative_end,negative_index = heappop(latest)
            assert -negative_end>position
            ends[-negative_end] -= 1
            active -= 1
            rejected.add(-negative_index)
    assert active==0
    return [index for index in range(len(requests)) if index not in rejected]


def verify_selection(full):
    rng = np.random.default_rng(610119)
    checked = 0
    for size in range(3,9 if full else 5):
        for trial in range(160 if full else 6):
            demand = [tuple(sorted(rng.choice(size,2,replace=False))) for item in range(1+trial%10)]
            capacity = rng.integers(0,4,size=size)
            occupancy = np.array([[int(left<place<right) for place in range(size)] for left,right in demand])
            selected = select(capacity,demand)
            feasible = np.asarray(list(product((0,1),repeat=len(demand))))
            assert np.all(occupancy[selected].sum(0)<=capacity)
            assert len(selected)==feasible[(feasible@occupancy<=capacity).all(1)].sum(1).max()
            checked += 1
    return checked


def retain(program,blocks,changes,limit,adjacent=False):
    batches,counts,saved = program
    packed = [(record,gap,cached.copy()) for record,gap,cached in batches]
    spare = np.full((len(counts)+1,len(batches)),limit,np.int64)
    recent = {}
    choices = defaultdict(list)
    position = 0
    for block,changed in zip(blocks,changes,strict=True):
        recent = {key:last for key,last in recent.items() if not (key[0][2]&changed)}
        remaining = len(block)
        while remaining:
            record,gap,cached = packed[position]
            remaining -= len(record.record['terms'])
            assert remaining>=0
            occurrences = defaultdict(int)
            for message,key in enumerate(record.record['keys']):
                sender,receiver,value = key
                spare[receiver,position] -= 1
                if record.record['parents'][message]:
                    continue
                identity = key,occurrences[key]
                occurrences[key] += 1
                if identity in recent and not cached[message]:
                    left = recent[identity]
                    if not adjacent or position==left+1:
                        choices[receiver].append((left,position,message,identity))
                recent[identity] = position
            position += 1
    assert position==len(packed) and spare.min()>=0
    traffic,held = list(counts),list(saved)
    extra = distant = 0
    for receiver,intervals in choices.items():
        accepted = select(spare[receiver],[(left,right) for left,right,message,key in intervals])
        for index in accepted:
            left,right,message,identity = intervals[index]
            sender,dest,value = identity[0]
            assert not packed[right][2][message] and receiver==dest
            packed[right][2][message] = True
            spare[receiver,left+1:right] -= 1
            edge = max(sender,receiver)-1
            traffic[edge] -= 1
            held[edge] += 1
            extra += 1
            distant += int(right>left+1)
    assert min(traffic)>=0 and spare.min()>=0 and sum(counts)-sum(traffic)==extra
    return (packed,traffic,held),int(limit-spare.min()),extra,distant


def verify_frames(full):
    checks = 0
    for repeats in range(1,5 if full else 3):
        for outcomes in product((0,1),repeat=2+2*repeats):
            left,right = outcomes[:2]
            for reverse in (False,True):
                amplitudes = []
                for first,second,third in product((0,1),repeat=3):
                    source = first^second
                    remote = source^left
                    forwarded = remote^right
                    sign = left^right
                    phase = 1.+0j
                    target = 1.+0j
                    correction = 0
                    for stage in range(repeats):
                        result,erase = outcomes[2+2*stage:4+2*stage]
                        child = remote^third^result
                        angle = .17*(stage+1)
                        phase *= np.exp(1j*angle*((child^left^result)+(forwarded^sign)))
                        target *= np.exp(1j*angle*((source^third)+source))
                        phase *= (-1)**(erase*(child^third))
                        correction ^= erase
                        third ^= 1
                    if reverse:
                        phase *= (-1)**(correction*remote)
                    else:
                        phase *= (-1)**(correction*source)
                    amplitudes.append(phase/target)
                assert np.allclose(amplitudes,amplitudes[0],rtol=0,atol=1e-12)
                checks += 1
    return checks


def verify_forwarding():
    checks = 0
    for first,second,erase_child,erase_parent in product((0,1),repeat=4):
        for count in range(1,4):
            matrix = np.zeros((8,8),complex)
            ideal = np.zeros_like(matrix)
            for state in range(8):
                source = (state&3).bit_count()%2
                control = state>>2
                for new in range(2):
                    output = (state&3)+4*new
                    mixer = (-1)**(control*new)/np.sqrt(2)
                    ideal[output,state] = mixer*np.exp(1j*(.31*(source^control)+.47*(source^new)+count*.13*source))
                    for near,far in product((0,1),repeat=2):
                        send_child = far^near^control
                        send_parent = near^source
                        if (send_parent,send_child)!=(first,second):
                            continue
                        angle = .31*(far^second^first)+.47*(near^first^new)+count*.13*(near^first)
                        feedback = erase_child*(far^control)+erase_parent*near+(erase_parent^erase_child)*source
                        matrix[output,state] += mixer*np.exp(1j*angle)*(-1)**feedback/4
            ratio = matrix[0,0]/ideal[0,0]
            assert abs(abs(ratio)-.25)<1e-12 and np.allclose(matrix,ratio*ideal,rtol=0,atol=1e-12)
            checks += 1
    return checks
