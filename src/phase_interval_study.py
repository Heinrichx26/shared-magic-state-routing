"""Evaluate retention on previously unused layouts with placement and batch order fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from phase_bound import REFERENCE,compile_plan,simulate
from phase_budget import partitioned
from phase_inputs import widths,problem
from phase_intervals import changed_inputs,retain,verify_frames,verify_forwarding,verify_selection
from phase_limits import METHODS,PILOTS,identify
from phase_network import FABRICS,partition,tree
from phase_packing import packed_plans
from phase_pipeline import STREAM,streams
from phase_service import OUT


ARMS = ('reference','early','within','adjacent','interval','locked','reserved','serial','adapted','extended')
CONTRASTS = {'full':(4,0),'early':(1,0),'within':(2,1),'consecutive':(3,2),'gaps':(4,3),
             'reuse':(4,1),'release':(4,5),'access':(4,6),'overlap':(4,7),'adapted_gaps':(9,8)}


def compare(plans,blocks,gaps,changes,limit,tapes,used):
    original = {}
    within = {}
    adjacent = {}
    pilot = {}
    for index in REFERENCE:
        original[index] = compile_plan(plans[index],blocks,limit,False,False)
        within[index] = compile_plan(plans[index],blocks,limit,True,False)
        adjacent[index] = retain(within[index],blocks,changes,limit,True)[0]
        pilot[index] = [[simulate(plan,gaps[0],tape,used,early)[0] for tape in tapes[:PILOTS]]
                        for plan,early in ((original[index],False),(adjacent[index],True))]
    def choose(selection,options):
        return min(REFERENCE,key=lambda index:(sum(pilot[index][selection]),sum(options[index][1]),index))
    ref = choose(0,original)
    alt = choose(1,adjacent)
    retained,peak,extra,distant = retain(within[ref],blocks,changes,limit)
    extended,alt_peak,alt_extra,alt_distant = retain(within[alt],blocks,changes,limit)
    assert sum(adjacent[ref][1])-sum(retained[1])==distant
    assert sum(adjacent[alt][1])-sum(extended[1])==alt_distant
    variants = (original[ref],original[ref],within[ref],adjacent[ref],retained,retained,retained,retained,adjacent[alt],extended)
    records = {}
    for arm,plan in zip(ARMS,variants,strict=True):
        early = arm not in ('reference','locked')
        observed = [simulate(plan,gaps[0],tape,used,early,arm=='reserved',arm=='serial',arm=='reference' and test==0)
                    for test,tape in enumerate(tapes[PILOTS:])]
        cap = adjacent[alt][1] if arm in ('adapted','extended') else original[ref][1]
        assert all(0<=pairs<=bound for pairs,bound in zip(plan[1],cap,strict=True))
        highest = max(item.peak for item,delay,mask in plan[0])
        if plan is retained or plan is extended:
            highest = peak if plan is retained else alt_peak
        assert highest<=limit
        records[arm] = dict(times=[elapsed for elapsed,served in observed],departures=[served for elapsed,served in observed],
                            peak=highest,link=plan[1],reused=plan[2])
    return dict(reference=ref,alternative=alt,pilot=pilot,distant=distant,alt_distant=alt_distant,
                extra=extra,alt_extra=alt_extra,batches=len(plans[ref]),arms=records)


def deployment(task):
    size,draw,full = task
    tapes = [streams(size,draw,index,.35) for index in range(PILOTS+(12 if full else 2))]
    used = np.zeros((size-1,STREAM),np.bool_)
    rows = []
    for name,width in widths().items():
        if full and name.startswith('uf') and int(name.split('-')[1])<7:
            continue
        if not full and name not in ('sat_n11','multiply_n13','adder_n28','ising_n26','qft_n18','uf20-01','uf50-01'):
            continue
        local = partition(width,size,draw)
        blocks,words,gaps = problem(name,local)
        changes = changed_inputs(name,local,blocks)
        for kind in FABRICS if full else ('binary',):
            parent = tree(size,kind)
            cache = {}
            for capacity in (8,16):
                plans = partitioned(parent,local,blocks,words,gaps,capacity,cache,False)
                plans.extend(packed_plans(parent,local,blocks,words,gaps,capacity))
                result = compare(plans,blocks,gaps,changes,capacity,tapes,used)
                result.update(name=name,family=identify(name),size=size,kind=kind,draw=draw,capacity=capacity)
                rows.append(result)
    assert len(rows)==(84 if full else 14) and not used.any()
    audit = []
    for trial,(calendar,links) in enumerate(tapes[PILOTS:]):
        duration = max(row['arms']['interval']['times'][trial] for row in rows)
        for edge,(arrivals,pairs,alive,states,departures) in enumerate(links):
            arrivals_at = np.flatnonzero(arrivals)
            assert len(arrivals_at)==len(departures) and np.all(np.diff(departures)>0)
            assert np.all(departures>=arrivals_at)
            size_active = int(np.searchsorted(departures,duration))
            waits = departures[:size_active]-arrivals_at[:size_active]+1
            audit.append(dict(size=size,draw=draw,trial=trial+PILOTS,edge=edge,through=duration,
                              counts=np.bincount(waits).tolist(),requests=size_active))
        assert sum(item['requests'] for item in audit[-len(links):])==max(row['arms']['interval']['departures'][trial] for row in rows)
    print('Fixed placements',size,draw,len(rows),flush=True)
    return rows,audit


def statistics(rows,full):
    durations = np.array([[row['arms'][arm]['times'] for arm in ARMS] for row in rows],float)
    counts = np.array([[sum(row['arms'][arm]['link']) for arm in ARMS] for row in rows])
    groups = sorted(set((row['size'],row['draw']) for row in rows))
    labels = np.array([groups.index((row['size'],row['draw'])) for row in rows])
    trials = durations.shape[2]
    rng = np.random.default_rng(353906)
    first,second = np.array(list(CONTRASTS.values())).T
    def gains(values):
        return 100*(1-values[...,first]/values[...,second])
    intervals = []
    for group in range(100 if full else 1):
        sample = rng.integers(trials,size=(30,len(groups),trials))
        weights = (sample[:,:,:,None]==np.arange(trials)).sum(2)
        intervals.extend(gains(np.einsum('brt,rkt->brk',weights[:,labels],durations)).mean(1))
    times = durations.mean(2)
    deltas = gains(times)
    return dict(cases=len(rows),mean=deltas.mean(0).tolist(),traffic=gains(counts).mean(0).tolist(),
                ci=np.percentile(intervals,[2.5,97.5],axis=0).tolist(),totals=gains(times.sum(0)).tolist(),
                pairs=counts.sum(0).tolist(),slots=times.mean(0).tolist(),faster=(deltas>0).sum(0).tolist(),
                ties=(deltas==0).sum(0).tolist(),fewer=(counts[:,first]<counts[:,second]).sum(0).tolist(),
                both=((deltas>0)&(counts[:,first]<counts[:,second])).sum(0).tolist())


def study(full):
    checks = dict(sweeps=verify_selection(full),branches=verify_frames(full),maps=verify_forwarding())
    print('Independent checks',checks,flush=True)
    if full:
        tasks = [(size,draw,True) for size in (4,8) for draw in range(20,23)]
        with ProcessPoolExecutor(max_workers=min(2,os.cpu_count() or 1)) as pool:
            results = list(pool.map(deployment,tasks))
            rows = [row for values,links in results for row in values]
            audit = [item for values,links in results for item in links]
    else:
        rows,audit = deployment((4,1,False))
    assert len({(item['size'],item['draw'],item['trial'],item['edge']) for item in audit})==len(audit)
    assert all(sum(item['counts'])==item['requests'] for item in audit)
    print('Unique departures',sum(item['requests'] for item in audit),flush=True)
    summary = {}
    for group in ('all','8','16','Fourier','Boolean','SATLIB','Ising','QASMBench'):
        subset = [row for row in rows if group in ('all',str(row['capacity']),row['family']) or
                  (group=='QASMBench' and row['family']!='SATLIB')]
        record = statistics(subset,full)
        summary[group] = record
        print(group,len(subset),np.round(record['mean'],3),round(record['traffic'][0],3),record['both'][0],flush=True)
    return dict(verified=True,checks=checks,methods=METHODS,reference=REFERENCE,arms=ARMS,pilots=PILOTS,audit=audit,
                comparisons=CONTRASTS,summary=summary,records=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_interval_study_smoke.json').read_bytes())['verified']
    result = study(mode=='full')
    (OUT/f'phase_interval_study_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
