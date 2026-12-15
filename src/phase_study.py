"""Run the tree communication experiments and record matched timing traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from phase_network import PUBLIC,ENCODINGS,FABRICS,POLICIES,compile_block,density,partition,qasm_blocks,reed_muller,time_block,tree


OUT = Path(__file__).resolve().parents[1]/'results'


def cases(full):
    for name in PUBLIC if full else PUBLIC[::2]:
        yield name,int(name.split('_n')[1]),qasm_blocks(name)
    for width in ((16,32) if full else (16,)):
        for encoding in ENCODINGS:
            for radius in (3,width):
                yield encoding+('_full' if radius==width else '_short'),width,[density(width,encoding,radius)]
    for variables,order in ([(4,2),(5,2),(6,2),(7,2),(6,3),(7,3)] if full else [(5,2),(6,2)]):
        width,columns = reed_muller(variables,order)
        yield 'reed_muller_'+str(order)+'_'+str(variables),width,[columns]


def report(rows):
    for family in dict.fromkeys(row['family'] for row in rows):
        subset = [row for row in rows if row['family']==family]
        pairs = np.array([row['traffic'] for row in subset])
        elapsed = np.array([row['times'] for row in subset]).mean(axis=1)[:,:,1]
        print(family,len(subset),'pairs',pairs.mean(0).round(1),'time saved',np.round(100*(1-elapsed[:,5:6]/elapsed).mean(0),1),flush=True)


def study(full):
    records = []
    for case,(family,width,blocks) in enumerate(cases(full)):
        for size in ((4,8) if full else (4,)):
            for topology,kind in enumerate(FABRICS if full else FABRICS[:2]):
                parent = tree(size,kind)
                for draw in range(6 if full else 2):
                    local = partition(width,size,draw)
                    random = np.random.default_rng([773405,case,size,topology,draw])
                    traces = []
                    costs = []
                    for columns in blocks:
                        compiled = compile_block(parent,local,columns)
                        costs.append(compiled)
                        traces.append(time_block(parent,compiled,random,32 if full else 4,1))
                    traffic = [sum(sum(block[policy]['edges']) for block in costs) for policy in range(len(POLICIES))]
                    peak = [max(block[policy]['peak'] for block in costs) for policy in range(len(POLICIES))]
                    records.append(dict(family=family,width=width,size=size,kind=kind,draw=draw,traffic=traffic,peak=peak,
                                        times=np.sum(traces,axis=0).tolist(),blocks=costs))
        print('Verified',family,width,len(blocks),flush=True)
    report(records)
    return dict(verified=True,policies=POLICIES,metrics=['transfer','total','busiest','slow_links','slow_phases'],records=records)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_study_smoke.json').read_bytes())['verified']
    result = study(mode=='full')
    (OUT/f'phase_study_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
