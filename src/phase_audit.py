"""Fixed-angle matching certificates and block-paired performance estimates."""

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np

from phase_network import DATA,PUBLIC,FABRICS,partition,qasm_blocks,tree
from phase_tree import bits,cut,subtrees


OUT = Path(__file__).resolve().parents[1]/'results'


def fixed_angles(name):
    width = int(name.split('_n')[1])
    labels = [1<<index for index in range(width)]
    blocks = []
    terms = []
    for line in (DATA/(name+'.qasm')).read_text(encoding='utf8').splitlines():
        wires = [int(index) for index in re.findall(r'q\[(\d+)\]',line)]
        if line.startswith('cx '):
            labels[wires[1]] ^= labels[wires[0]]
        elif line.startswith(('rz(','u1(')):
            angle = line.split('(')[1].split(')')[0]
            mask = labels[wires[0]]
            assert mask.bit_count() in (1,2)
            if mask.bit_count()==2:
                if 'pi' in angle:
                    assert re.fullmatch(r'-?pi/\d+',angle) and int(angle.split('/')[1])>1
                else:
                    assert Fraction(angle)!=0
            terms.append(mask)
        elif terms:
            blocks.append(terms)
            terms = []
    assert not terms and blocks==qasm_blocks(name)
    active = []
    for block in blocks:
        edges = [tuple(bits(term)) for term in block if term.bit_count()==2]
        if edges:
            graph = nx.Graph(edges)
            assert graph.number_of_edges()==len(edges) and nx.is_forest(graph)
            active.append((block,edges))
    return width,active


def verify(rows):
    counts = []
    for name in PUBLIC:
        subset = [row for row in rows if row['family']==name]
        if not subset:
            continue
        width,blocks = fixed_angles(name)
        tested = total = 0
        for row in subset:
            local = partition(width,row['size'],row['draw'])
            parent = tree(row['size'],row['kind'])
            pairs = 0
            for side in subtrees(parent,local)[1:]:
                for columns,edges in blocks:
                    crossing = nx.Graph()
                    crossing.add_edges_from((left,right) for left,right in edges if ((side>>left)^(side>>right))&1)
                    matching = nx.max_weight_matching(crossing,maxcardinality=True)
                    assert len(matching)==cut(columns,side)[1].bit_count()
                    tested += 1
                    pairs += len(matching)
            assert pairs==row['traffic'][5]==row['traffic'][2]
            total += pairs
        counts.append(dict(name=name,blocks=len(blocks),instances=len(subset),cuts=tested,pairs=total))
    return counts


def statistics(rows,full):
    durations = np.array([row['runs'] for row in rows],float)
    durations = durations[:,:,:,[0,4,5,6,7,8]]
    indices = np.arange(len(rows))
    reduced = np.array([row['frame_five'] for row in rows])
    extended = np.array([row['frame_six'] for row in rows])
    controls = np.array([row['best_five'] for row in rows])
    tape = durations.transpose(0,2,3,1)
    reference = tape[indices,controls[:,0],controls[:,1]]
    time = np.stack([tape[:,5,4],tape[:,5,2],tape[indices,extended,4],reference,tape[indices,reduced,4],tape[:,5,3],tape[:,5,5]],axis=-1)
    def savings(means):
        return 100*(1-means[...,[0,2,2,0,0]]/means[...,[1,3,4,5,6]]).mean(axis=-2)
    groups = sorted(set((row['size'],row['draw']) for row in rows))
    rng = np.random.default_rng(971302)
    repeats = 3000 if full else 40
    blocks = []
    for size,draw in groups:
        index = [position for position,row in enumerate(rows) if row['size']==size and row['draw']==draw]
        block = time[index]
        weights = rng.multinomial(block.shape[1],np.full(block.shape[1],1/block.shape[1]),repeats)
        means = (weights@block.transpose(1,0,2).reshape(block.shape[1],-1)).reshape(repeats,len(index),-1)
        blocks.append(savings(means))
    intervals = np.percentile(np.mean(blocks,axis=0),[2.5,97.5],axis=0).T
    means = time.mean(1)
    point = savings(means)
    traffic = np.asarray([row['traffic'] for row in rows])
    assert np.all(traffic[:,5]<=traffic[:,:5].min(1))
    gains = 100*(1-traffic[:,5]/traffic[:,:5].min(1))
    sensitivity = {str(premium):float(100*(1-(1+premium)*means[:,0]/means[:,1]).mean())
                   for premium in (.05,.1,.15,.2)}
    return dict(names=['fixed','portfolio','increment','local_start','forward_only'],estimates=point.round(6).tolist(),
                intervals=intervals.round(6).tolist(),slot_premium=sensitivity,
                break_even=float(point[0]/(100-point[0])),forward_break_even=float(point[4]/(100-point[4])),best_pairs=float(gains.mean()),
                strict=int((gains>0).sum()),fixed_pairs=float(100*(1-traffic[:,5]/traffic[:,4]).mean()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_audit_smoke.json').read_bytes())['verified']
    data = json.loads((OUT/f'phase_service_{mode}.json').read_bytes())
    records = data['records']
    report = dict(verified=True,forest=verify(records),timing=statistics(records,mode=='full'),
                  requests=sum(item[0] for row in data['audits'] for item in row['totals'][4:]))
    print(report,flush=True)
    (OUT/f'phase_audit_{mode}.json').write_text(json.dumps(report,indent=1),encoding='utf8')
