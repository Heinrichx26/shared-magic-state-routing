"""Find the smallest extra relay set for each single outage before a multicast."""

import argparse
from collections import deque
from itertools import combinations
import json

import numpy as np

from mesh_inputs import extract
from mesh_service import fabric
from mesh_study import prepare
from phase_service import OUT


def search(graph,sources,targets,failed,allowed):
    pending = deque(sorted(sources))
    reached = {node:None for node in pending}
    while pending:
        site = pending.popleft()
        if site in targets:
            route = []
            while site is not None:
                route.append(site)
                site = reached[site]
            return set(reached),route
        for other,index in graph[site]:
            if index!=failed and other in allowed and other not in reached:
                reached[other] = site
                pending.append(other)
    return set(reached),[]


def required(graph,sites,root,failed,universe,enumerate_sets=False):
    left,_ = search(graph,{root},set(),failed,sites)
    if left==sites:
        return 0
    right = sites-left
    reached,path = search(graph,left,right,failed,universe)
    assert len(path)>=3 and not sites.intersection(path[1:-1])
    rebuilt = sites.union(path)
    assert search(graph,{root},set(),failed,rebuilt)[0]==rebuilt
    if enumerate_sets:
        extra = sorted(universe-sites)
        smallest = next(count for count in range(len(extra)+1) if any(
            sites<=search(graph,{root},set(),failed,sites.union(group))[0] for group in combinations(extra,count)))
        assert smallest==len(path)-2
    return len(path)-2


def repair(width,size,kind,layout,work):
    owner,rates,seed,programs,scenarios,bound = prepare(work,width,size,kind,layout,(8,))
    actions,choices,depths,starts,offsets = programs[0][0][0]
    edges = fabric(size,kind)
    graph = [[] for node in range(size)]
    for index,(first,last) in enumerate(edges):
        graph[first].append((last,index))
        graph[last].append((first,index))
    universe = set(range(size))
    members = [{int(site)} for site in owner]
    selected = [[] for site in owner]
    for wire,receiver,begin,options in actions:
        members[wire].add(int(receiver))
        selected[wire].append(int(choices[begin,1]))
    extra = np.zeros(len(edges),int)
    disrupted = np.zeros_like(extra)
    rerouted = np.zeros_like(extra)
    for wire,sites in enumerate(members):
        assert len(selected[wire])==len(sites)-1
        assert search(graph,{owner[wire]},set(),-1,sites)[0]==sites
        for failed in selected[wire]:
            cost = required(graph,sites,owner[wire],failed,universe,size==8)
            disrupted[failed] += 1
            extra[failed] += cost
            rerouted[failed] += int(cost==0)
    assert disrupted.sum()==len(actions)==scenarios[0]['pairs']
    return dict(width=width,size=size,kind=kind,layout=layout,pairs=len(actions),disrupted=disrupted.tolist(),
                rerouted=rerouted.tolist(),extra=extra.tolist())


def report(records):
    overhead = [np.array(row['extra'])/row['pairs'] for row in records]
    unchanged = sum(sum(row['rerouted']) for row in records)
    pairs = sum(row['pairs'] for row in records)
    return dict(circuits=len(records),outages=sum(map(len,overhead)),affected=pairs,unchanged=unchanged,
                mean=100*np.mean([values.mean() for values in overhead]),maximum=100*max(map(max,overhead)),
                average_worst=100*np.mean([max(values) for values in overhead]),
                no_extra=sum(int((values==0).sum()) for values in overhead))


def study(mode):
    source = json.loads((OUT/f'mesh_study_{mode}.json').read_bytes())['records']
    work = {row['width']:None for row in source}
    rows = []
    for row in source:
        if row['limit']==8:
            width = row['width']
            if work[width] is None:
                work[width] = extract(width)[0]
            entry = repair(width,row['size'],row['kind'],row['layout'],work[width])
            assert entry['pairs']==row['pairs']
            rows.append(entry)
    statistics = {key:report([row for row in rows if key in ('all',row['kind'])]) for key in ('all','grid','cube')}
    print(statistics,flush=True)
    return dict(verified=True,summary=statistics,records=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'mesh_repair_smoke.json').read_bytes())['verified']
    result = study(mode)
    (OUT/f'mesh_repair_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
