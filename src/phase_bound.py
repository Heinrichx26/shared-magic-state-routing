"""Paired validation of local memory limits and per-edge Bell pair budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from phase_budget import partitioned
from phase_inputs import widths,problem
from phase_limits import METHODS,PILOTS,identify,replay
from phase_network import FABRICS,partition,tree
from phase_overlap import replay_edge
from phase_packing import packed_plans
from phase_pipeline import RELEASE,STREAM,streams
from phase_reuse import carry,transmit
from phase_service import OUT


REFERENCE = (0,1,2,3,4,9,10,13)
ARMS = ('reference','retention','release','both','limited','reserve','serial','no_reuse','no_release','matched','fast_base')
CONTRASTS = ('retain','release','both','limited','access','overlap','retention_at_winner','release_at_winner','vs_matched','matched_vs_ref','vs_fast')


def compile_plan(schedule,blocks,capacity,keep,order):
    compiled = carry(schedule,blocks,capacity,keep,order)
    edges = np.zeros(len(schedule[0][0].record['edges']),int)
    held = np.zeros_like(edges)
    for record,delay,mask in compiled:
        edges += record.record['edges']
        for index in np.flatnonzero(mask):
            sender,receiver,controls = record.record['hops'][index]
            held[max(sender,receiver)-1] += 1
    return compiled,(edges-held).tolist(),held.tolist()


def simulate(plan,start,tape,used,early,reserve=False,serial=False,verify=False):
    calendar,links = tape
    availability = calendar[0 if reserve else 2]
    batches,counts,reused = plan
    elapsed = start
    for record,delay,cached in batches:
        elapsed = transmit(availability,*record.program,elapsed,used,cached,early,serial)+delay
    assert elapsed<RELEASE
    delivered = 0
    for edge,(arrivals,pairs,alive,states,reference) in enumerate(links):
        count,spent = replay_edge(arrivals,pairs,alive,states,used[edge],reference,elapsed,False)
        assert spent==counts[edge]
        delivered += count
    used[:,:elapsed] = False
    if verify:
        assert not early and not any(reused) and not reserve and not serial
        assert (elapsed,delivered)==replay([(record,delay) for record,delay,mask in batches],start,availability,links,used,4)
    return elapsed,delivered


def evaluate(plans,blocks,gaps,capacity,tapes,used):
    options = {}
    def material(index,keep=False,order=False):
        key = index,keep,order
        if key not in options:
            options[key] = compile_plan(plans[index],blocks,capacity,keep,order)
        return options[key]
    def pilot(plan,early):
        return [simulate(plan,gaps[0],tape,used,early)[0] for tape in tapes[:PILOTS]]
    initial = {index:pilot(material(index),False) for index in REFERENCE}
    ref = min(REFERENCE,key=lambda index:(sum(initial[index]),sum(material(index)[1]),index))
    original = material(ref)
    bound = np.array(original[1])
    assert bound.sum()>0
    allowed = {}
    fast = {}
    for index in range(len(plans)):
        trial = material(index,True,True)
        if np.all(np.array(trial[1])<=bound):
            allowed[index] = pilot(trial,True)
        if index in REFERENCE and np.all(np.array(material(index)[1])<=bound):
            fast[index] = pilot(material(index),True)
    assert ref in allowed and ref in fast
    def pick(indices):
        return min(indices,key=lambda index:(sum(allowed[index]),sum(material(index,True,True)[1]),index))
    winner = pick(allowed)
    matched = pick([index for index in REFERENCE if index in allowed])
    fast_id = min(fast,key=lambda index:(sum(fast[index]),sum(material(index)[1]),index))
    chosen = material(winner,True,True)
    fixed = material(ref,True)
    arms = [(original,False,False,False),(fixed,False,False,False),(original,True,False,False),
            (fixed,True,False,False),(chosen,True,False,False),(chosen,True,True,False),
            (chosen,True,False,True),(material(winner),True,False,False),(chosen,False,False,False),
            (material(matched,True,True),True,False,False),(material(fast_id),True,False,False)]
    outcomes = {}
    for arm,(program,early,reserve,serial) in zip(ARMS,arms,strict=True):
        result = [simulate(program,gaps[0],tape,used,early,reserve,serial,arm=='reference' and trial==0)
                  for trial,tape in enumerate(tapes[PILOTS:])]
        outcomes[arm] = dict(times=[time for time,served in result],departures=[served for time,served in result],
                             link=program[1],reused=program[2],peak=max(item.peak for item,delay,mask in program[0]))
    assert all(row['peak']<=capacity for row in outcomes.values())
    for arm in ARMS:
        if arm!='no_reuse':
            assert np.all(np.array(outcomes[arm]['link'])<=bound)
    return dict(reference=ref,winner=winner,matched=matched,fast_id=fast_id,initial=initial,allowed=allowed,fast=fast,arms=outcomes)


def deployment(task):
    size,draw,full = task
    tapes = [streams(size,draw,index,.35) for index in range(PILOTS+(12 if full else 2))]
    used = np.zeros((size-1,STREAM),np.bool_)
    rows = []
    for name,width in widths().items():
        if name.startswith('uf') and not 4<=int(name.split('-')[1])<=6:
            continue
        if not full and name not in ('sat_n11','multiply_n13','adder_n28','ising_n26','qft_n18','uf20-04','uf50-04'):
            continue
        local = partition(width,size,draw)
        blocks,words,gaps = problem(name,local)
        for kind in FABRICS if full else ('binary',):
            parent = tree(size,kind)
            cache = {}
            for capacity in (8,16):
                plans = partitioned(parent,local,blocks,words,gaps,capacity,cache)
                plans.extend(packed_plans(parent,local,blocks,words,gaps,capacity))
                row = evaluate(plans,blocks,gaps,capacity,tapes,used)
                row.update(family=identify(name),name=name,size=size,draw=draw,kind=kind,capacity=capacity)
                rows.append(row)
    assert len(rows)==(84 if full else 14)
    print('Checked deployment',size,draw,len(rows),flush=True)
    return rows


def statistics(rows,full):
    samples = np.array([[row['arms'][arm]['times'] for arm in ARMS] for row in rows],float)
    pairs = np.array([[sum(row['arms'][arm]['link']) for arm in ARMS] for row in rows])
    groups = sorted(set((row['draw'],row['size']) for row in rows))
    labels = np.array([groups.index((row['draw'],row['size'])) for row in rows])
    trials = samples.shape[-1]
    random = np.random.default_rng(88172)
    def contrast(means):
        return 100*(1-means[...,[1,2,3,4,4,4,4,4,4,9,4]]/means[...,[0,0,0,0,5,6,7,8,9,0,10]]).mean(-2)
    mean = samples.mean(2)
    draws = []
    for step in range(100 if full else 1):
        choices = random.integers(trials,size=(30,len(groups),trials))
        weights = (choices[:,:,:,None]==np.arange(trials)).sum(2)
        draws.extend(contrast(np.einsum('brt,rkt->brk',weights[:,labels],samples)/trials))
    estimates = contrast(mean)
    return dict(cases=len(rows),mean=estimates.tolist(),ci=np.percentile(draws,[2.5,97.5],axis=0).tolist(),
                traffic=100*(1-pairs[:,4]/pairs[:,0]).mean(),cached=100*(1-pairs[:,1]/pairs[:,0]).mean(),
                fewer=int(np.sum(pairs[:,4]<pairs[:,0])),faster=int(np.sum(mean[:,4]<mean[:,0])),
                tied=int(np.sum(mean[:,4]==mean[:,0])),both=int(np.sum((pairs[:,4]<pairs[:,0])&(mean[:,4]<mean[:,0]))),
                changed=int(sum(row['reference']!=row['winner'] for row in rows)))


def study(full):
    jobs = [(size,draw,full) for size in (4,8) for draw in range(17,20)]
    if full:
        with ProcessPoolExecutor(max_workers=min(2,os.cpu_count() or 1)) as pool:
            rows = [row for output in pool.map(deployment,jobs) for row in output]
    else:
        rows = deployment((4,0,False))
    summary = {}
    for group in ('all','8','16','Fourier','Boolean','SATLIB','Ising','QASMBench'):
        subset = [row for row in rows if group in ('all',str(row['capacity']),row['family']) or
                  (group=='QASMBench' and row['family']!='SATLIB')]
        record = statistics(subset,full)
        summary[group] = record
        print(group,len(subset),np.round(record['mean'],2),round(record['traffic'],3),record['faster'],record['both'],flush=True)
    return dict(verified=True,methods=METHODS,reference=REFERENCE,pilots=PILOTS,comparisons=CONTRASTS,summary=summary,records=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_bound_smoke.json').read_bytes())['verified']
    result = study(mode=='full')
    (OUT/f'phase_bound_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
