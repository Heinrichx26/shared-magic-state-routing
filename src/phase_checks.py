"""Exhaustive cut checks and independent quantum branch verification."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from phase_tree import bits,cut,execute,placement,plan,subtrees


OUT = Path(__file__).resolve().parents[1]/'results'


def explicit_rank(columns):
    vectors = {0}
    for column in columns:
        vectors |= {value^column for value in vectors}
    return len(vectors).bit_length()-1


def brute(columns,side,distinct):
    def price(rows):
        return len(set(rows)-{0}) if distinct else explicit_rank(rows)
    best = len(columns)+1
    for state in range(1<<len(columns)):
        value = price([column & ~side for term,column in enumerate(columns) if state>>term & 1])
        value += price([column & side for term,column in enumerate(columns) if not state>>term & 1])
        if value<best:
            best,smallest = value,state
        elif value==best:
            smallest &= state
    return best,smallest


def branch_test(local,columns,events,phases,seed):
    width = sum(mask.bit_count() for mask in local)
    angles = np.random.default_rng(seed).uniform(-np.pi,np.pi,len(columns))
    labels = np.arange(1<<width)
    def parity(wires):
        return np.bitwise_xor.reduce(wires,axis=0)
    target = np.ones(len(labels),complex)
    for column,angle in zip(columns,angles):
        target *= np.exp(1j*angle*parity([(labels>>item)&1 for item in bits(column)]))
    count = 0
    for outcomes in product((0,1),repeat=2*len(events)):
        registers = [[(labels>>wire)&1 for wire in bits(mask)] for mask in local]
        amplitudes = np.ones(len(labels),complex)
        frames = [[0]*len(group) for group in registers]
        for step,(origin,destination,vector,recipe) in enumerate(events):
            source = parity([registers[origin][wire] for wire in bits(recipe)])
            observed = outcomes[step]
            bell_half = observed ^ source
            registers[destination].append(bell_half)
            frame = observed
            for wire in bits(recipe):
                frame ^= frames[origin][wire]
            frames[destination].append(frame)
            amplitudes /= np.sqrt(2.)
        for host,index,recipe in phases:
            value = parity([registers[host][wire] for wire in bits(recipe)])
            sign = 0
            for wire in bits(recipe):
                sign ^= frames[host][wire]
            amplitudes *= np.exp(1j*angles[index]*(value^sign))
        corrections = [[0]*len(group) for group in registers]
        for step,(origin,destination,vector,recipe) in enumerate(reversed(events)):
            outcome = outcomes[len(events)+step]
            measured = registers[destination].pop()
            amplitudes *= (1-2*outcome*measured)/np.sqrt(2.)
            message = outcome ^ corrections[destination].pop()
            for wire in bits(recipe):
                corrections[origin][wire] ^= message
        for group,flags in zip(registers,corrections):
            assert len(group)==len(flags)
            for value,flag in zip(group,flags):
                amplitudes *= 1-2*flag*value
        relative = amplitudes*(2**len(events))/target
        assert abs(abs(relative[0])-1)<1e-11 and np.max(np.abs(relative-relative[0]))<1e-11
        count += 1
    return count


def run(full):
    rng = Random(528119)
    checks = branches = tested = total = 0
    for trial in range(600 if full else 24):
        size = rng.randrange(2,6)
        parent = [-1]+[rng.randrange(node) for node in range(1,size)]
        local = [3<<(2*node) for node in range(size)]
        columns = rng.sample(range(1,1<<(2*size)),rng.randint(1,8))
        for distinct in (False,True):
            assign,witnesses = placement(parent,local,columns,distinct)
            sent = plan(parent,local,columns,assign,'distinct' if distinct else 'basis')
            events,phases = execute(parent,local,columns,assign,sent)
            for node,side in enumerate(subtrees(parent,local)[1:],1):
                inside,independent = cut(columns,side,distinct)
                assert (independent.bit_count(),inside)==brute(columns,side,distinct)
                assert len(sent[node,parent[node]])+len(sent[parent[node],node])==independent.bit_count()
                checks += 1
            if not distinct and len(events)<=4 and trial<(150 if full else 12):
                branches += branch_test(local,columns,events,phases,trial)
                tested += 1
                total += len(events)
    return dict(verified=True,cuts=checks,quantum_cases=tested,messages=total,branches=branches)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_checks_smoke.json').read_bytes())['verified']
    result = run(mode=='full')
    print(result)
    (OUT/f'phase_checks_{mode}.json').write_text(json.dumps(result,indent=1),encoding='utf8')
