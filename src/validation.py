"""Frozen layouts and balanced pilot selection on new independent streams."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from critical_path import refine
from dependency import protected
from frontier import circuit, remap
from mixed_service import samples
from replay import OUT


def compare(row, full, alternate=False):
    width = row['ports']
    rates,repeat = row['rates'],row['repeat']
    count = row['count']
    capacity = width-2*count
    graph,operations = circuit(row['name'])[:2]
    baseline = ['uniq_swap','lar_swap','chen_swap','anneal_swap','surrogate_swap','joint_swap']
    primary = ['joint_swap']
    second = ['joint_swap']
    variants = {tag:(np.asarray(record['groups']),record['mask']) for tag,record in row['methods'].items()}
    groups,mask = variants['joint_swap']
    for smooth in (1.,4.,16.,64.,256.):
        label = 'path_'+str(int(smooth))
        variants[label] = refine(graph,operations,groups,mask,rates,repeat,count,smooth)
        primary.append(label)
        if alternate:
            another = 'cycle_'+str(int(smooth))
            variants[another] = refine(graph,operations,*variants[label],rates,repeat,count,smooth)
            second.append(another)
    clocks = {tag:[] for tag in variants}
    keys = {}
    for tag,(assignment,installed) in variants.items():
        assert installed.bit_count()==count and np.ptp(np.bincount(assignment,minlength=width))<=1
        key = (tuple(assignment),installed)
        if key not in keys:
            keys[key] = (remap(graph,operations,assignment),[])
        keys[key][1].append(tag)
    pilot = 8 if full else 2
    samples_per_cell = 32 if full else 4
    for draw in range(pilot+samples_per_cell):
        if draw == pilot:
            pools = [('portfolio',baseline),('critical',primary)]
            if alternate:
                pools.append(('alternating',second))
            selected = {name:min(pool,key=lambda tag:sum(clocks[tag])) for name,pool in pools}
        chunks = []
        inputs = None
        for (_,installed),(mapped,labels) in keys.items():
            if draw>=pilot and all(label.startswith(('path_','cycle_')) and label not in selected.values() for label in labels):
                continue
            while True:
                if inputs is None:
                    seed = [271879 if full else 76359,width,row['trial'],draw,len(chunks)]
                    if alternate:
                        seed.append(18492)
                    chunks.append(samples(width,rates,repeat,seed,32768))
                    assert len(chunks) <= 40
                    inputs = tuple(np.concatenate(parts) for parts in zip(*chunks)) if len(chunks)>1 else chunks[0]
                values = protected(*mapped,capacity,installed,*inputs,0)
                if values[0]>0:
                    break
                inputs = None
            assert values[1] == 0
            for label in labels:
                clocks[label].append(values[0])
    measurements = {tag:times[pilot:] for tag,times in clocks.items() if not tag.startswith(('path_','cycle_'))}
    for name,tag in selected.items():
        measurements[name] = clocks[tag][pilot:]
    assert all(len(times)==samples_per_cell for times in measurements.values())
    return dict(name=row['name'],ports=width,trial=row['trial'],repeat=repeat,
                pilots={tag:values[:pilot] for tag,values in clocks.items()}, selected=selected, times=measurements,
                paths={tag:[groups.tolist(),mask] for tag,(groups,mask) in variants.items() if tag.startswith(('path_','cycle_'))})


def estimates(records,full,primary='critical'):
    random = np.random.default_rng(804711)
    output = {}
    for width in (8,16):
        cases = [row for row in records if row['ports']==width]
        trials = sorted({row['trial'] for row in cases})
        repeats = len(cases[0]['times']['joint'])
        draws = random.integers(repeats,size=(3000 if full else 32,len(trials),repeats))
        output[width] = {}
        print('Ports',width,flush=True)
        for tag in cases[0]['times']:
            paired = []
            for row in cases:
                indices = draws[:,trials.index(row['trial'])]
                ratio = []
                for method in (primary,tag):
                    times = np.asarray(row['times'][method])
                    ratio.append(np.r_[times.mean(),times[indices].mean(axis=1)])
                paired.append(100*(1-ratio[0]/ratio[1]))
            average = np.mean(paired,axis=0)
            interval = np.quantile(average[1:],[.025,.975])
            point = np.asarray(paired)[:,0]
            output[width][tag] = dict(mean=float(average[0]),interval=interval.tolist(),wins=int((point>0).sum()),
                                      ties=int((point==0).sum()),minimum=float(point.min()),maximum=float(point.max()))
            print(tag,round(average[0],3),interval.round(2),int((point>0).sum()),flush=True)
    return output


def run(full,alternate=False):
    data = json.loads((OUT/('frontier_full.json' if full else 'frontier_smoke.json')).read_bytes())
    results = []
    with threadpool_limits(limits=1):
        for index,row in enumerate(data['records']):
            results.append(compare(row,full,alternate))
            if index%8==7:
                print('Validated',index+1,flush=True)
    return dict(verified=True, records=results, summary=estimates(results,full,'alternating' if alternate else 'critical'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'validation_smoke.json').read_bytes())['verified']
    result = run(mode=='full')
    (OUT/f'validation_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
