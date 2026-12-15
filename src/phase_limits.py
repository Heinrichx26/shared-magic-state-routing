"""Paired complete circuits under the same finite memory and protected link service."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np

from phase_budget import partitioned
from phase_inputs import BOOLEAN,problem,widths
from phase_network import FABRICS,POLICIES,PUBLIC,partition,tree
from phase_overlap import replay_edge,run_block
from phase_packing import packed_plans
from phase_pipeline import STREAM,RELEASE,streams
from phase_service import OUT


METHODS = POLICIES[:6]+('extra5','extra10','extra25','packed_wire','packed_distinct','packed_rank','packed_parallel','packed_fixed')
PILOTS = 4


def identify(name):
    if name in PUBLIC:
        return 'Fourier' if name.startswith('qft') else 'Ising'
    return 'Boolean' if name in BOOLEAN else 'SATLIB'


def replay(schedule,initial,calendar,links,used,rule):
    elapsed = initial
    expected = 0
    for record,delay in schedule:
        expected += record.pairs
        elapsed,_ = run_block(calendar,*record.program,elapsed,rule,used)
        elapsed += delay
    assert elapsed<RELEASE,elapsed
    delivered = sent = 0
    for edge,(arrivals,pairs,alive,states,reference) in enumerate(links):
        completed,transfers = replay_edge(arrivals,pairs,alive,states,used[edge],reference,elapsed,False)
        delivered += completed
        sent += transfers
    assert expected==sent
    used[:,:elapsed] = False
    return elapsed,delivered


def measurements(plans,gaps,tapes,used,capacity):
    scores = []
    previous = {}
    for index,schedule in enumerate(plans):
        peak = max(record.peak for record,delay in schedule)
        assert peak<=capacity
        links = np.sum([record.record['edges'] for record,delay in schedule],axis=0)
        key = tuple((id(record),gap) for record,gap in schedule)
        if key in previous:
            scores.append(scores[previous[key]])
            continue
        times = []
        for calendars,sources in tapes:
            times.append(replay(schedule,gaps[0],calendars[2],sources,used,4))
        previous[key] = index
        scores.append(dict(peak=peak,link=links.tolist(),pairs=int(links.sum()),batches=len(schedule),
                           times=[row[0] for row in times],served=[row[1] for row in times],
                           extra=sum(record.gain>0 for record,delay in schedule),
                           enabled=sum(record.unlocked for record,delay in schedule)))
    for budget,score in zip((5,10,25),scores[6:]):
        assert score['pairs']<=scores[5]['pairs']*(100+budget)//100
        assert score['pairs']==scores[5]['pairs']+score['extra']
    def choose(indices):
        return min(indices,key=lambda index:(sum(scores[index]['times'][:PILOTS]),scores[index]['pairs'],index))
    selections = [choose(range(5)),choose(range(6))]
    for index in (6,7,8):
        selections.append(choose(range(5,index+1)))
    selections.extend([choose(range(9)),choose([*range(5),9,10,13]),choose(range(len(plans))),
                       choose([*range(6),9,10,11,12,13])])
    arms = []
    for index in sorted({5,selections[4],selections[7]}):
        reserved,serial = [],[]
        for calendars,sources in tapes[PILOTS:]:
            reserved.append(replay(plans[index],gaps[0],calendars[0],sources,used,4)[0])
            serial.append(replay(plans[index],gaps[0],calendars[2],sources,used,2)[0])
        arms.append(dict(plan=index,reserved=reserved,serial=serial))
    return dict(scores=scores,selected=selections,controls=arms)


def deployment(job):
    size,draw,full = job
    trials = 12 if full else 2
    tapes = [streams(size,draw,trial,.35) for trial in range(PILOTS+trials)]
    used = np.zeros((size-1,STREAM),np.bool_)
    rows = []
    for name,width in widths().items():
        if name.startswith('uf') and int(name.split('-')[1])>3:
            continue
        if not full and name not in ('sat_n11','multiply_n13','adder_n28','qft_n18','ising_n26','uf20-01','uf50-01'):
            continue
        local = partition(width,size,draw)
        blocks,words,gaps = problem(name,local)
        for kind in FABRICS if full else ('binary',):
            parent = tree(size,kind)
            cache = {}
            for capacity in (8,16):
                plans = partitioned(parent,local,blocks,words,gaps,capacity,cache)
                plans.extend(packed_plans(parent,local,blocks,words,gaps,capacity))
                outcome = measurements(plans,gaps,tapes,used,capacity)
                outcome.update(family=identify(name),name=name,width=width,size=size,draw=draw,kind=kind,capacity=capacity,
                               terms=sum(map(len,blocks)),multibody=sum(mask.bit_count()>=3 for block in blocks for mask in block))
                rows.append(outcome)
    print('Verified',size,draw,len(rows),flush=True)
    return rows


def rates(row):
    records = row['scores']
    pairs = np.array([record['pairs'] for record in records],float)
    times = np.array([record['times'][PILOTS:] for record in records],float)
    alternative,base,small,medium,large,prior,adaptive,selected,plain = row['selected']
    control = next(study for study in row['controls'] if study['plan']==large)
    return np.array([times[5],times[4],times[alternative],times[base],times[small],times[medium],times[large],
                     control['reserved'],control['serial'],times[8],times[prior],times[adaptive],times[selected],times[plain]]),pairs


def report(rows):
    for family in ('all','Ising','Fourier','Boolean','SATLIB'):
        for limit in (8,16):
            group = [row for row in rows if row['capacity']==limit and family in ('all',row['family'])]
            if not group:continue
            times,pairs = map(np.asarray,zip(*(rates(row) for row in group)))
            mean = times.mean(2)
            print(family,limit,len(group),'traffic vs best, fixed',np.round(100*np.mean(1-pairs[:,5:6]/np.stack([pairs[:,:5].min(1),pairs[:,4]],1),0),3),
                  'time vs fixed, 5, basis, reserved, serial, plus25 vs basis',
                  np.round(100*np.mean(1-mean[:,[6,6,6,6,6,9]]/mean[:,[1,2,0,7,8,0]],0),3),
                  'extra',sum(row['scores'][row['selected'][4]]['extra']>0 for row in group),
                  'new vs old, matched, full, packed min pairs vs best, old basis',
                  np.round([100*np.mean(1-mean[:,12]/mean[:,column]) for column in (3,11,10)]+[
                  100*np.mean(1-pairs[:,11]/pairs[:,[0,1,2,3,4,9,10,13]].min(1)),100*np.mean(1-pairs[:,11]/pairs[:,5])],2))


def study(full):
    jobs = [(size,draw,full) for size in ((4,8) if full else (4,)) for draw in (range(14,17) if full else (1,))]
    if full:
        with ProcessPoolExecutor(max_workers=min(2,os.cpu_count() or 1)) as pool:
            rows = [row for result in pool.map(deployment,jobs) for row in result]
    else:
        rows = deployment(jobs[0])
    report(rows)
    return dict(verified=True,methods=METHODS,pilots=PILOTS,records=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_limits_smoke.json').read_bytes())['verified']
    study_data = study(mode=='full')
    (OUT/f'phase_limits_{mode}.json').write_text(json.dumps(study_data,separators=(',',':')),encoding='utf8')
