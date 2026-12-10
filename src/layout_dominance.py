"""Enumerate the vertices of the uniform eight-by-eight transportation polytope."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, islice, permutations

import numpy as np

from telemetry_study import ROOT, costs_for, instance


def study(scale):
    full=scale=='full'; base=ROOT/'results/assessment'
    if full:
        assert json.loads((base/'smoke/layout_dominance.json').read_bytes())['checked']
    fabric,split,demand=instance('two1'); costs,patterns=costs_for(fabric,split)
    lookup={tuple(row):index for index,row in enumerate(patterns)}
    loads=np.asarray([sum(value for port,value in enumerate(demand) if group>>port&1) for group in range(1,len(costs))])
    assert patterns.shape==(64,6) and split==3
    permutations_array=np.array(list(islice(permutations(range(8)),40320 if full else 127)),np.int8)
    curves={}; counts={}; marginal=Fraction(5,24)
    for selected in combinations(range(6),5):
        mask=np.isin(np.arange(6),selected); retained=[lookup[tuple(row*mask)] for row in patterns]
        rank=costs.reshape((len(costs),64))[1:,retained].reshape(-1,8,8)
        fractions=[Fraction(int(count),int(64*load)) for count,load in zip(rank.sum((1,2)),loads,strict=True)]
        if min(fractions)!=marginal:
            continue
        values=[]
        for offset in range(0,len(permutations_array),128):
            options=permutations_array[offset:offset+128]; numerator=rank[:,np.arange(8),options].sum(2)
            minima=(numerator/loads[:,None]).argmin(axis=0)
            values.extend([str(Fraction(int(numerator[group,index]),8*int(loads[group]))) for index,group in enumerate(minima)])
        name=''.join(str(site+1) for site in selected)
        counts[name]=dict(Counter(values)); curves[name]=[Fraction(value) for value in values]
    assert len(curves)==4 and set(counts['12356'])=={'5/24'}
    strict=[sum(1 for values in curves.values() if values[index]<marginal) for index in range(len(permutations_array))]
    assert all(max(values)<=marginal for values in curves.values())
    if full:
        assert len(permutations_array)==40320
    out=dict(checked=True,permutations=len(permutations_array),capacity_counts=counts,number_slower=dict(Counter(strict)))
    (base/scale/'layout_dominance.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));study(parser.parse_args().scale)
