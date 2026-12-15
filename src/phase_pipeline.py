"""Replay the same physical links under different service and rotation schedules."""

import argparse
import json
import re

import numpy as np

from phase_network import DATA,PUBLIC,compile_block,partition,qasm_blocks,tree
from phase_overlap import LABELS,instructions,replay_edge,run_block
from phase_service import OUT,dedicated,encoded,residual
from phase_study import cases


VARIANTS = LABELS+('reserved_overlap',)
STREAM = 131072
RELEASE = 122880


def circuit_clock(name,local):
    library = json.loads((DATA/'rotations.json').read_bytes())
    assert library['pi/4']=='t' and library['-pi/4']=='d'
    lengths = []
    gaps = []
    words = []
    work = np.zeros(len(local),np.int64)
    elapsed = gates = measurements = 0
    for line in (DATA/(name+'.qasm')).read_text(encoding='utf8').splitlines():
        if line.startswith(('rz(','u1(','cx ')):
            if not words:
                elapsed += int(work.max())
                work.fill(0)
            if not line.startswith('cx '):
                words.append(len(library[line.split('(')[1].split(')')[0]]))
            continue
        if words:
            lengths.append(words)
            words = []
            gaps.append(elapsed)
            elapsed = 0
        if line.startswith('barrier '):
            elapsed += int(work.max())
            work.fill(0)
        elif line.startswith(('h ','measure ')):
            wire = int(re.search(r'q\[(\d+)\]',line)[1])
            owners = [index for index,mask in enumerate(local) if (mask>>wire)&1]
            assert len(owners)==1
            work[owners[0]] += 1
            measurements += int(line.startswith('measure '))
            gates += 1
        else:
            assert not line.strip() or line.startswith(('OPENQASM','creg','qreg','include','//'))
    assert not words and measurements==sum(mask.bit_count() for mask in local)
    assert list(map(len,lengths))==list(map(len,qasm_blocks(name)))
    gaps.append(elapsed+int(work.max()))
    return gaps,lengths,gates


def streams(size,draw,trial,load):
    random = np.random.default_rng([226021,size,draw,trial])
    rates = random.permutation(np.resize([.1,.2,.4,.7],size-1))
    calendars = np.empty((3,size-1,STREAM+1),np.int32)
    links = []
    for edge,rate in enumerate(rates):
        arrivals,pairs,alive,states = [random.random(STREAM)<probability for probability in (load*rate,rate,.95**2,.8)]
        arrivals[RELEASE:] = False
        reference = dedicated(np.flatnonzero(arrivals),pairs,alive,states)
        for position,(reserve,keep) in enumerate(((True,True),(False,False),(False,True))):
            calendar,served = residual(arrivals,pairs,alive,states,reserve,keep)
            assert np.array_equal(served,reference)
            calendars[position,edge] = calendar
        links.append((arrivals,pairs,alive,states,reference))
    return calendars,links


def workloads(rows,full,holdout=False):
    catalog = {(family,width):blocks for family,width,blocks in cases(full)}
    for row in rows:
        size,draw,family,parameter = (row[key] for key in ('size','draw','family','parameter'))
        if family=='distance':
            local,columns = encoded(size,parameter,draw)
            blocks = [columns]
        else:
            local = partition(parameter,size,draw)
            blocks = catalog[family,parameter]
        parent = tree(size,row['kind'])
        layers = [compile_block(parent,local,block,True)[5] for block in blocks]
        traffic = sum(len(layer['hops']) for layer in layers)
        assert traffic==row['traffic'][5]
        logical = [instructions(layer) for layer in layers]
        if not holdout:
            yield row,'block',logical,[0]*(len(layers)+1),traffic,0
        if family in PUBLIC:
            gaps,words,gates = circuit_clock(family,local)
            for index,layer in enumerate(layers):
                if layer['hops']:
                    gaps[index+1] += max(mask.bit_count() for mask in local)
            if not holdout:
                yield row,'logical',logical,gaps,traffic,gates
            expanded = [instructions(layer,lengths) for layer,lengths in zip(layers,words)]
            yield row,'synthesis',expanded,gaps,traffic,gates
            balanced = []
            for block,lengths,layer in zip(blocks,words,layers):
                mapped = compile_block(parent,local,block,True,lengths)[5]
                for key in ('edges','parents','hops','peak'):
                    assert mapped[key]==layer[key]
                balanced.append(instructions(mapped,lengths))
                assert balanced[-1][4].max()<=expanded[len(balanced)-1][4].max()
            yield row,'weighted',balanced,gaps,traffic,gates


def measure(work,calendars,links,used,trial,load):
    row,clock,layers,gaps,traffic,gates = work
    durations,hidden,requests = [],[],[]
    for index,rule in enumerate((0,1,2,3,4,4)):
        calendar = calendars[0 if index==5 else min(rule,2)]
        elapsed = gaps[0]
        early = 0
        for layer,delay in zip(layers,gaps[1:]):
            elapsed,slots = run_block(calendar,*layer,elapsed,rule,used)
            elapsed += delay
            early += slots
        assert elapsed<=RELEASE,(row['family'],clock,elapsed)
        if clock=='block' and index==1 and load==.35:
            assert elapsed==row['runs'][trial][5][7]
        total = sent = 0
        for edge,(arrivals,pairs,alive,states,reference) in enumerate(links):
            count,dispatched = replay_edge(arrivals,pairs,alive,states,used[edge],reference,elapsed+1,rule==1)
            total += count-int(count>0 and reference[count-1]==elapsed)
            sent += dispatched
        assert sent==traffic
        used[:,:elapsed] = False
        durations.append(elapsed)
        hidden.append(early)
        requests.append(total)
    return durations,hidden,requests


def effects(records,full,paired=None):
    times = np.array([row['times'] for row in records],float)
    groups = sorted(set((row['size'],row['draw']) for row in records))
    labels = np.array([groups.index((row['size'],row['draw'])) for row in records])
    random = np.random.default_rng(33721)
    trials = times.shape[1]
    def contrast(means):
        if paired is not None:
            return 100*(1-means[...,[10,10,10,10]]/means[...,[4,0,6,11]]).mean(axis=-2)
        return 100*(1-means[...,[2,2,3,4,4,4]]/means[...,[0,1,2,2,5,0]]).mean(axis=-2)
    if paired is not None:
        for first,second in zip(records,paired,strict=True):
            assert all(first[key]==second[key] for key in ('family','draw','size','kind','traffic','load','gaps'))
        times = np.concatenate([times,np.array([row['times'] for row in paired],float)],axis=-1)
    estimates = contrast(times.mean(axis=1))
    samples = []
    for batch in range(100 if full else 2):
        draws = random.integers(trials,size=(30,len(groups),trials))
        weights = (draws[:,:,:,None]==np.arange(trials)).sum(axis=2)
        means = np.einsum('bur,urv->buv',weights[:,labels],times)/trials
        samples.extend(contrast(means))
    intervals = np.percentile(samples,[2.5,97.5],axis=0)
    numerator,denominator = (4,0) if paired is None else (10,4)
    return dict(mean=estimates.tolist(),limits=intervals.tolist(),settings=len(records),
                improve=int(np.sum(times[:,:,numerator].sum(1)<times[:,:,denominator].sum(1))),
                tied=int(np.sum(times[:,:,numerator].sum(1)==times[:,:,denominator].sum(1))),
                active=int(sum(sum(run[4] for run in row['requests']) for row in records)))


def study(full):
    mode = 'full' if full else 'smoke'
    source = json.loads((OUT/f'phase_service_{mode}.json').read_bytes())['records']
    groups = sorted(set((row['size'],row['draw']) for row in source))
    records = []
    checks = []
    for size,draw in groups+[(size,draw+6) for size,draw in groups]:
        holdout = (size,draw) not in groups
        if holdout:
            inputs = []
            for row in source:
                if (row['size'],row['draw'])!=(size,draw-6) or row['family'] not in PUBLIC:
                    continue
                local = partition(row['parameter'],size,draw)
                parent = tree(size,row['kind'])
                traffic = sum(sum(compile_block(parent,local,block)[5]['edges']) for block in qasm_blocks(row['family']))
                inputs.append(dict(row,draw=draw,traffic=[None]*5+[traffic]))
        else:
            inputs = [row for row in source if (row['size'],row['draw'])==(size,draw)]
        work = list(workloads(inputs,full,holdout))
        used = np.zeros((size-1,STREAM),np.bool_)
        for load in ((.35,) if holdout else (.35,.70)):
            selected = [item for item in work if load==.35 or item[1]=='logical']
            results = []
            for row,clock,layers,gaps,traffic,gates in selected:
                record = {key:row[key] for key in ('family','parameter','size','draw','kind')}
                record.update(clock=clock,load=load,traffic=traffic,gaps=sum(gaps),local=gates,times=[],hidden=[],requests=[],holdout=holdout)
                results.append(record)
            for trial in range(12 if full else 2):
                calendars,links = streams(size,draw,trial+4,load)
                for item,record in zip(selected,results):
                    times,hidden,requests = measure(item,calendars,links,used,trial,load)
                    record['times'].append(times)
                    record['hidden'].append(hidden)
                    record['requests'].append(requests)
                for clock in sorted(set(item[1] for item in selected)):
                    subset = [row for row in results if row['clock']==clock]
                    common = min(min(row['times'][-1]) for row in subset)
                    longest = max(row['times'][-1][4] for row in subset)
                    completions = [int(sum(np.searchsorted(link[-1],stop) for link in links)) for stop in (common,longest)]
                    checks.append([load,clock,size,draw,trial,*completions])
            records.extend(results)
        print('Physical replay',size,draw,len(work),flush=True)
    stats = {}
    for load,clock in ((.35,'block'),(.35,'logical'),(.35,'synthesis'),(.70,'logical')):
        subset = [row for row in records if row['load']==load and row['clock']==clock and not row['holdout']]
        for family in ('all','ising','qft'):
            group = [row for row in subset if family=='all' or row['family'].startswith(family)]
            label = f'{load}_{clock}_{family}'
            stats[label] = effects(group,full)
            print(label,np.round(stats[label]['mean'],3),stats[label]['improve'],flush=True)
        stats[f'{load}_{clock}_distinct'] = np.sum([row[-2:] for row in checks if row[:2]==[load,clock] and tuple(row[2:4]) in groups],axis=0).tolist()
    for holdout in (False,True):
        for family in ('all','ising','qft'):
            original,weighted = [[row for row in records if row['clock']==clock and row['holdout']==holdout
                                 and (family=='all' or row['family'].startswith(family))] for clock in ('synthesis','weighted')]
            label = ('holdout_' if holdout else 'initial_')+family
            stats[label] = effects(original,full,weighted)
            print(label,np.round(stats[label]['mean'],3),stats[label]['improve'],stats[label]['tied'],flush=True)
    return dict(verified=True,variants=VARIANTS,comparisons=['retained_vs_reserved','retained_vs_discard','direct_vs_retained',
                'overlap_vs_retained','overlap_vs_reserved_overlap','overlap_vs_reserved'],
                weighted_comparisons=['vs_original_overlap','vs_original_reserved','vs_weighted_reserved','vs_weighted_reserved_overlap'],
                statistics=stats,checks=checks,records=records)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_pipeline_smoke.json').read_bytes())['verified']
    result = study(mode=='full')
    (OUT/f'phase_pipeline_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
