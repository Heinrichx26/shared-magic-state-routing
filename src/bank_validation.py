"""Sharpness, held-out finite-sample bounds and a discrete capacity decision."""

import argparse
import json
import math
from fractions import Fraction

import numpy as np

from bank_transport import transport
from routing import grid_fabric
from telemetry_study import ROOT, analyze, bank_counts, costs_for, instance, linkage_table


def extremal(breadth):
    tiles = [(column, row) for column in range(breadth) for row in range(3)]
    fabric = grid_fabric(tiles, [(column, 0) for column in range(breadth)], [(0, 2)], [0])
    scenarios = np.vstack((np.eye(breadth,dtype=np.int64),np.zeros((1,breadth),dtype=np.int64),
                           np.ones((1,breadth),dtype=np.int64)))
    ranks = linkage_table(*fabric.arguments(), scenarios)[1]
    assert ranks.tolist() == [1] * breadth + [0,1]
    return dict(outputs=breadth, marginal_rate=str(Fraction(1,breadth)), bank_rate='1', factor=breadth)


def finite_sample(samples, seed, costs, patterns, left, right, direction, truth):
    generator = np.random.default_rng(seed)
    fit_left, test_left = generator.multinomial(samples,left/left.sum(),2).astype(np.int64)
    fit_right, test_right = generator.multinomial(samples,right/right.sum(),2).astype(np.int64)
    groups = len(costs)-1
    confidence = math.sqrt(math.log(2*groups/.05)/(2*samples))
    certified, plugin = float('inf'), float('inf')
    for mask, matrix in enumerate(costs[1:],1):
        load = sum(weight for port,weight in enumerate(direction) if mask & (1 << port))
        value, _, left_dual, right_dual = transport(matrix,fit_left,fit_right)
        estimate = (left_dual @ test_left + right_dual @ test_right)/samples
        penalty = (np.ptp(left_dual) + np.ptp(right_dual))*confidence
        certified = min(certified,max(0.,estimate-penalty)/load)
        plugin = min(plugin,value/(samples*load))
    return dict(samples_per_bank_per_split=samples,seed=seed,exact=truth,point=plugin,
                lower95=certified,covers=bool(certified<=truth+1e-12))


def select_design():
    from itertools import combinations

    fabric,left_size,direction = instance('two1')
    costs, patterns = costs_for(fabric,left_size)
    counts = bank_counts(3,'independent',0)
    indices = {tuple(pattern):index for index,pattern in enumerate(patterns)}
    rows = []
    for count in range(7):
        choices=[]
        for subset in combinations(range(6),count):
            present = np.asarray([factory in subset for factory in range(6)],dtype=np.int64)
            projected = [indices[tuple(pattern*present)] for pattern in patterns]
            clipped = np.ascontiguousarray(costs.reshape(len(costs),-1)[:,projected].reshape(costs.shape))
            rates = analyze(clipped,patterns,counts,counts,direction)['rates']
            choices.append(dict(sites=subset,rates=rates))
        rows.append(dict(count=count,choices=choices,
                         frontier={key:str(max(Fraction(choice['rates'][key]) for choice in choices))
                                   for key in ['marginals','banks','product']}))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    scale=parser.parse_args().scale
    out=ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((out.parent/'smoke/bank_validation.json').read_bytes())['complete']
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for layout in (['two1','three'] if scale=='full' else ['two1']):
        fabric,left_size,direction=instance(layout)
        costs,patterns=costs_for(fabric,left_size)
        for kind in (['independent','sampled'] if scale=='full' else ['independent']):
            left=bank_counts(left_size,kind,51811)
            right=bank_counts(len(fabric.source_arcs)-left_size,kind,51812)
            rates=analyze(costs,patterns,left,right,direction)['rates']
            for samples in ([128,512,2048,8192] if scale=='full' else [128]):
                for seed in range(32 if scale=='full' else 2):
                    result=finite_sample(samples,71203+seed,costs,patterns,left,right,direction,float(Fraction(rates['banks'])))
                    records.append(dict(layout=layout,law=kind,marginal=str(rates['marginals']),**result))
    designs=select_design()
    result=dict(complete=True,sharpness=[extremal(breadth) for breadth in ([1,2,3,4,8,16,32] if scale=='full' else [2,4])],
                finite_sample=records,enabled_factory_frontier=designs)
    (out/'bank_validation.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print('samples',len(records),'frontier',[(row['count'],row['frontier']) for row in designs])


if __name__=='__main__':
    main()
