"""Run the upstream DasCot annealed layer selector under its native boundary rules."""

import argparse
import importlib
import json
import random
import subprocess
import sys
import types
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np

from phase_routes import OrientedFabric


ROOT = Path(__file__).resolve().parents[1]
COMMIT = '97c12a5e22cf16e37288c60a0a5735c58c6fe8ca'


def load_upstream(checkout):
    if subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip() != COMMIT:
        raise ValueError('Unexpected upstream revision')
    package = types.ModuleType('dascot_upstream')
    package.__path__ = [str(checkout/'src/wisq')]
    sys.modules[package.__name__] = package
    return importlib.import_module('dascot_upstream.sarouting')


def validate(width, height, fixed, positions, buffers, routes):
    used = set()
    selected_targets = set()
    for qubit, path in routes:
        assert qubit not in selected_targets and path[0] in buffers and len(path) == len(set(path))
        assert not (used | fixed | set(positions.values())).intersection(path)
        assert all(0 <= col < width and 0 <= row < height for col, row in path)
        assert all(abs(left[0]-right[0]) + abs(left[1]-right[1]) == 1 for left, right in zip(path,path[1:]))
        assert path[-1][0] == positions[qubit][0] and abs(path[-1][1] - positions[qubit][1]) == 1
        used.update(path)
        selected_targets.add(qubit)


def case(upstream, width, demand, seed, mode, reference=False):
    random.seed(seed)
    np.random.seed(seed)
    generator = np.random.default_rng(seed)
    height = 11
    faces = [(column,row) for column in (0,width-1) for row in (2,5,8)]
    buffers = {index:(1 if col==0 else width-2,row) for index,(col,row) in enumerate(faces)}
    columns = list(range(2,width-2,2 if mode=='sparse' else 1))
    available = [(col,row) for row in range(1,height-1,2) for col in columns]
    numbers = generator.choice(len(available),size=min(2*demand,len(available)),replace=False)
    positions = {index:available[int(number)] for index,number in enumerate(numbers)}
    mapping = {qubit:row*width+col for qubit,(col,row) in positions.items()}
    chosen = sorted(map(int,generator.choice(len(mapping),size=demand,replace=False)))
    gates = {index:(qubit,) for index,qubit in enumerate(chosen)}
    arch = dict(width=width,height=height,magic_states=[row*width+col for col,row in faces])
    start = perf_counter()
    native,orders = upstream.best_realizable_set_found(gates,gates,arch,mapping,'random','criticality',
                                                      {index:1 for index in gates},1,10,0.1,0.1,False)
    author_seconds = perf_counter()-start
    native_paths = [(gate[0],[(point%width,point//width) for point in reversed(path)]) for _,gate,path in native]
    validate(width,height,set(faces),positions,set(buffers.values()),native_paths)
    start = perf_counter()
    fabric = OrientedFabric(width,height,set(faces),positions,buffers,exclusive_buffers=False)
    computed = fabric.batch(buffers,{qubit:1 for qubit in chosen})
    rank_seconds = perf_counter()-start
    validate(width,height,set(faces),positions,set(buffers.values()),[(qubit,path) for _,qubit,path in computed])
    assert len(computed) >= len(native)
    if reference:
        graph = nx.DiGraph()
        for tail,head,capacity in fabric.graph.links:
            graph.add_edge(tail,head,capacity=capacity)
        for qubit,terminal in zip(fabric.targets,fabric.terminals):
            graph.add_edge(terminal,'sink',capacity=int(qubit in chosen))
        assert nx.maximum_flow_value(graph,0,'sink') == len(computed)
    return dict(width=width,height=height,mode=mode,demand=demand,seed=seed,factories=faces,positions=positions,
                requested=chosen,author=len(native),exact=len(computed),orders=orders,author_seconds=author_seconds,
                exact_seconds=rank_seconds,reference=reference,author_paths=native_paths,exact_paths=computed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scale',choices=('smoke','full'))
    parser.add_argument('checkout',type=Path)
    options = parser.parse_args()
    upstream = load_upstream(options.checkout)
    directory = ROOT/'results/assessment'/options.scale
    directory.mkdir(exist_ok=True,parents=True)
    full = options.scale=='full'
    if full:
        assert json.loads((directory.parent/'smoke/dascot.json').read_bytes())['complete']
    trials = range(24) if full else range(2)
    rows = [case(upstream,width,demand,99301+seed,mode,reference=seed<2) for width in ([11,15] if full else [11])
            for demand in ([4,6,8] if full else [4,6]) for mode in ('sparse','compact') for seed in trials]
    result = dict(complete=True,commit=COMMIT,entry='sarouting.best_realizable_set_found',rows=rows)
    (directory/'dascot.json').write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')
    print(len(rows),sum(row['exact']>row['author'] for row in rows),flush=True)


if __name__=='__main__':
    main()
