"""Out-of-sample placement comparisons with exhaustive integer-flow evaluation."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from time import perf_counter

import numpy as np

from capacity import boundary_from_ranks
from dependence import nested_supply
from robust_placement import exact_robust_portfolio
from routing import grid_fabric
from telemetry_study import ROOT
from verify_placement import all_coalition_ranks, flow_graph


def layout(seed):
    generator = np.random.default_rng(seed)
    crossing_rows = set(generator.choice(6, size=1 + seed % 3, replace=False).tolist())
    crossings = [(4, row) for row in sorted(crossing_rows)]
    tiles = [(column, row) for row in range(6) for column in range(9) if column!=4 or row in crossing_rows]
    possible_sources = [(column, row) for column in (0,1,7,8) for row in range(3)]
    chosen = generator.choice(len(possible_sources),size=4,replace=False)
    factories = [possible_sources[index] for index in chosen]
    ports = [(0,5),(2,5),(5,5),(7,5),(8,5)]
    reserved = set(crossings + factories + ports)
    sites = [site for site in tiles if site not in reserved]
    candidates = [sites[index] for index in generator.choice(len(sites),size=10,replace=False)]
    demand = generator.integers(1,7,size=len(ports)).tolist()
    yields = [Fraction(int(value),8) for value in generator.integers(1,8,size=4)]
    fabric = grid_fabric(tiles,factories,ports,[0,0,1,1,1],crossings)
    return fabric,candidates,demand,yields


def exact_rate(fabric, sites, yields, demand):
    graph, added, endpoints = flow_graph(fabric,sites)
    states,masses = nested_supply([*yields,*([Fraction(1,2)]*len(sites))])
    sources = np.concatenate([fabric.source_arcs,added])
    ranks=all_coalition_ranks(graph.first,graph.following,graph.head,graph.capacity,fabric.graph.size,
                              sources,endpoints,states,masses)
    return boundary_from_ranks(ranks,int(masses.sum()),demand)['scale']


def evaluate(seed):
    fabric,candidates,demand,yields=layout(seed)
    start=perf_counter()
    search,*_=exact_robust_portfolio(fabric,candidates,2,yields,demand)
    search_seconds=perf_counter()-start
    start=perf_counter()
    pairs=list(combinations(range(len(candidates)),2))
    scores={pair:exact_rate(fabric,[candidates[index] for index in pair],yields,demand) for pair in pairs}
    enumeration_seconds=perf_counter()-start
    optimum=max(scores.values())
    assert search['complete'] and search['scale']==search['upper']==scores[search['portfolio']]==optimum
    single=[exact_rate(fabric,[site],yields,demand) for site in candidates]
    first=max(range(len(candidates)),key=single.__getitem__)
    greedy=max((pair for pair in pairs if first in pair),key=scores.__getitem__)
    def distance_sum(pair):
        sites=fabric.factory_tiles+tuple(candidates[index] for index in pair)
        return sum(weight*min(abs(site[0]-port[0])+abs(site[1]-port[1]) for site in sites)
                   for weight,port in zip(demand,fabric.program_tiles))
    median=min(pairs,key=distance_sum)
    return dict(seed=seed,candidates=candidates,ports=fabric.program_tiles,original=fabric.factory_tiles,
                crossings=fabric.bridge_tiles,demand=demand,yields=list(map(str,yields)),exact=str(optimum),
                reference_portfolio_count=len(pairs),search_evaluations=len(search['evaluated']),
                search_seconds=search_seconds,enumeration_seconds=enumeration_seconds,
                chosen=search['portfolio'],greedy=str(scores[greedy]),weighted_distance=str(scores[median]),
                uniform_random_mean=str(sum(scores.values(),Fraction(0))/len(pairs)),
                exact_ties=sum(value==optimum for value in scores.values()),
                exhaustive=[[list(pair),str(value)] for pair,value in scores.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    scale=parser.parse_args().scale
    directory=ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((directory.parent/'smoke/layout_holdout.json').read_bytes())['complete']
    rows=[evaluate(seed) for seed in (range(86123,86155) if scale=='full' else [90911,90912])]
    (directory/'layout_holdout.json').write_text(json.dumps(dict(complete=True,rows=rows),indent=1)+'\n',encoding='utf-8')
    print(scale,len(rows),sum(row['search_evaluations'] for row in rows),sum(row['reference_portfolio_count'] for row in rows))
