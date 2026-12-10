"""Compare partial-law bounds and test robustness to the partition of the same six outputs."""

import argparse
import json
from fractions import Fraction
from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog

from bank_transport import transport
from telemetry_study import ROOT, costs_for, instance


def arrange(counts, width):
    patterns = np.array(list(product((0, 1), repeat=width)))
    hits = np.asarray(counts) @ patterns
    order = sorted(range(len(counts)), key=lambda index: (
        min((hits[column] for column in range(width) if patterns[index,column]), default=sum(counts)+1), index))
    return np.repeat(order, np.asarray(counts)[order]), hits


def compare(row, costs, split, checks):
    left = np.array(row['left_counts'], dtype=np.int64)
    right = np.array(row['right_counts'], dtype=np.int64)
    right_width = int(len(right)).bit_length()-1
    ordered_left, marg_left = arrange(left, split)
    ordered_right, marg_right = arrange(right, right_width)
    marg = np.concatenate([marg_left, marg_right])
    powers = 2**np.arange(len(marg)-1, -1, -1)
    nested_indices = (np.arange(1,left.sum()+1)[:,None] <= marg) @ powers
    lower, upper = [], []
    for mask, matrix in enumerate(costs[1:], 1):
        load = sum(weight for index, weight in enumerate(row['demand']) if mask >> index & 1)
        numerator = max(matrix[:,0] @ left, matrix[0,:] @ right, matrix.ravel()[nested_indices].sum())
        lower.append(Fraction(int(numerator), int(left.sum())*load))
        upper.append(Fraction(int(matrix[ordered_left,ordered_right].sum()), int(left.sum())*load))
        if mask == row['limiting']['mask'] and checks:
            rows, cols = matrix.shape
            constraints = np.vstack([np.kron(np.eye(rows),np.ones(cols)),np.kron(np.ones(rows),np.eye(cols))])
            answer = linprog(matrix.ravel(), A_eq=constraints, b_eq=np.r_[left,right], bounds=(0,None), method='highs')
            assert answer.success and abs(answer.fun-row['limiting']['unit_cost']) < 1e-7
    marginal, exact = [Fraction(row['rates'][key]) for key in ('marginals','banks')]
    assert marginal <= min(lower) <= exact <= min(upper)
    return dict(layout=row['layout'],law=row['bank_law'],seed=row['seed'],profile=row['profile'],
                marginal=str(marginal),local_lower=str(min(lower)),exact=str(exact),threshold_upper=str(min(upper)),
                highs_checked=checks)


def partition_test(scale):
    fabric, _, demand = instance('two1')
    base, patterns = costs_for(fabric,3)
    index = {tuple(state): number for number,state in enumerate(patterns)}
    base = base.reshape(len(base),-1)
    rows = []
    for count in ([1,2,3] if scale=='full' else [2]):
        for first in combinations(range(6),count):
            second = tuple(position for position in range(6) if position not in first)
            if count == 3 and first[0] != 0:
                continue
            order = list(first + second)
            left = np.full(2**len(first), 64//2**len(first), dtype=np.int64)
            right = np.full(2**len(second), 64//2**len(second), dtype=np.int64)
            for active in [(0,1,2,3,4,5), (0,1,2,4,5)]:
                mask_sites = np.array([position in active for position in range(6)])
                permutation = [index[tuple(state[np.argsort(order)]*mask_sites)] for state in patterns]
                capacities = []
                for mask, values in enumerate(base[1:],1):
                    load = sum(weight for port,weight in enumerate(demand) if mask >> port & 1)
                    cost = values[permutation].reshape(len(left),len(right))
                    objective, *_ = transport(cost, left, right)
                    capacities.append(Fraction(int(objective),64*load))
                rows.append(dict(first=list(first),second=list(second),sites=list(active),rate=str(min(capacities))))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    scale=parser.parse_args().scale
    out=ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((out.parent/'smoke/bank_benchmarks.json').read_bytes())['complete']
    source=json.loads((out/'telemetry.json').read_bytes())
    cache, rows = {}, []
    for row in source['rows']:
        name=row['layout']
        if name not in cache:
            fabric,split,_=instance(name)
            cache[name]=(costs_for(fabric,split)[0],split)
        rows.append(compare(row,*cache[name],checks=True))
    partitions=partition_test(scale)
    result=dict(complete=True,rows=rows,partitions=partitions)
    (out/'bank_benchmarks.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print(scale, 'strict gain over local lower', sum(Fraction(row['exact'])>Fraction(row['local_lower']) for row in rows),
          'over partition decisions', len(partitions))


if __name__=='__main__':
    main()
