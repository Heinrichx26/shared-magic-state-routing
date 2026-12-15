"""Protected edge service for distributed parity operations on trees."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from numba import njit

from phase_network import FABRICS,POLICIES,compile_block,partition,tree
from phase_study import cases
from phase_tree import basis
from phase_dispatch import prepare,schedule

TRIALS = 12


OUT = Path(__file__).resolve().parents[1]/'results'


def encoded(size,rank,draw):
    width = 8
    local = [255<<(width*node) for node in range(size)]
    rng = Random(181400+size*10000+100*rank+draw)
    columns = []
    for owner in range(size-1):
        for left,right in [(owner,owner+1),(owner+1,owner)]:
            vectors = []
            while len(vectors)<rank:
                proposed = vectors+[rng.randrange(1,256)]
                if len(basis(proposed,(1<<len(proposed))-1))==len(proposed):
                    vectors = proposed
            for index in range(12):
                selected = rng.randrange(1,1<<rank)
                value = 0
                for item,vector in enumerate(vectors):
                    if selected>>item & 1:
                        value ^= vector
                columns.append((value<<(width*left)) | (rng.randrange(1,256)<<(width*right)))
    return local,columns


@njit(cache=True)
def residual(arrivals,generation,retention,states,reserve,keep_idle=False):
    length = len(generation)
    calendar = np.zeros(length,np.bool_)
    completions = np.empty(arrivals.sum(),np.int32)
    pending = served = 0
    stored = False
    for tick in range(length):
        pending += int(arrivals[tick])
        old = stored and retention[tick]
        fresh = generation[tick]
        if pending and states[tick] and (old or fresh):
            completions[served] = tick
            served += 1
            pending -= 1
            stored = old and fresh
        else:
            demand = pending>0 or (tick+1<length and arrivals[tick+1])
            calendar[tick] = old or (fresh and not (demand or reserve))
            stored = fresh and (keep_idle or old or not calendar[tick])
    assert pending==0
    following = np.full(length+1,length,np.int32)
    for tick in range(length-1,-1,-1):
        following[tick] = tick if calendar[tick] else following[tick+1]
    return following,completions


@njit(cache=True)
def dedicated(releases,pairs,alive,states):
    slots = np.empty(len(releases),np.int32)
    expiry = -1
    cursor = 0
    for tick in range(len(pairs)):
        if cursor==len(releases):
            break
        if not alive[tick]:
            expiry = -1
        if releases[cursor]<=tick and states[tick] and (expiry>=tick or pairs[tick]):
            slots[cursor] = tick
            cursor += 1
            if expiry<tick:
                continue
        if pairs[tick]:
            expiry = tick+1
    assert cursor==len(releases)
    return slots


def tapes(size,draw,trial,length,requests):
    random = np.random.default_rng([226021,size,draw,trial])
    rates = random.permutation(np.resize([.1,.2,.4,.7],size-1))
    calendars = np.empty((2,size-1,length+1),np.int32)
    totals = np.zeros(3,np.int64)
    for edge,rate in enumerate(rates):
        arrivals,pairs,alive,states = [random.random(length)<probability for probability in (.35*rate,rate,.95**2,.8)]
        arrivals[requests:] = False
        releases = np.flatnonzero(arrivals)
        reference = dedicated(releases,pairs,alive,states)
        for reserve in (0,1):
            schedule,finish = residual(arrivals,pairs,alive,states,reserve)
            assert np.array_equal(finish,reference)
            calendars[reserve,edge] = schedule
        totals += [len(reference),int(np.sum(reference-releases+1)),int(np.count_nonzero(reference<releases))]
    return calendars,totals


@njit(cache=True)
def clock(calendar,commands,rotation,scale,feedback,begin):
    free = np.full(len(rotation),begin,np.int64)
    links = np.zeros(len(rotation),np.int64)
    for point in range(len(commands)):
        origin,destination,controls = commands[point]
        edge = max(origin,destination)-1
        start = max(free[origin],free[destination])
        assert start<calendar.shape[1]-1
        sent = calendar[edge,start]
        assert start<=sent<calendar.shape[1]-1 and sent>=links[edge]
        links[edge] = sent+1
        free[origin] = free[destination] = sent+1+controls+2+feedback
    ready = free.max()
    free[:] = ready+rotation*scale
    for point in range(len(commands)-1,-1,-1):
        origin,destination,controls = commands[point]
        end = max(free[origin],free[destination])+1+feedback+controls
        free[origin] = free[destination] = end
    return int(free.max())


def simulate(records,calendars,elapsed):
    for index,row in enumerate(records):
        instructions = row['instructions']
        commands = instructions[0]
        rotation = instructions[-1]
        for position,(reserve,scale,delay) in enumerate([(0,1,1),(1,1,1),(0,4,1),(0,1,5)]):
            start = elapsed[index,position]
            elapsed[index,position] = clock(calendars[reserve],commands,rotation,scale,delay,start)
        for strategy in (1,2,3,4,5):
            begin = elapsed[index,3+strategy]
            elapsed[index,3+strategy] = schedule(calendars[0],*instructions,begin,strategy)


def study(full):
    results = []
    audits = []
    for size in ([4,8] if full else [4]):
        for draw in (range(2,8) if full else range(2)):
            work = []
            for rank in ([2,3,4,6,8] if full else [2,4,8]):
                local,columns = encoded(size,rank,draw)
                work.append(('distance',rank,local,[columns]))
            for family,width,blocks in cases(full):
                if family.startswith(('ising','qft','reed_')) or family.endswith('_short'):
                    work.append((family,width,partition(width,size,draw),blocks))
            for kind in (FABRICS if full else FABRICS[:2]):
                parent = tree(size,kind)
                for family,parameter,local,blocks in work:
                    compiled = [compile_block(parent,local,columns,True) for columns in blocks]
                    for block in compiled:
                        for record in block:
                            record['instructions'] = prepare(record)
                    results.append(dict(family=family,parameter=parameter,kind=kind,size=size,draw=draw,
                                        traffic=[sum(sum(row[index]['edges']) for row in compiled) for index in range(len(POLICIES))],
                                        peak=[max(row[index]['peak'] for row in compiled) for index in range(len(POLICIES))],
                                        layers=compiled,runs=[]))
            current = [item for item in results if item['size']==size and item['draw']==draw]
            totals = []
            for trial in range((TRIALS if full else 2)+4):
                calendars,checks = tapes(size,draw,trial,131072,122880)
                totals.append(checks.tolist())
                for item in current:
                    times = np.zeros((len(POLICIES),9),np.int64)
                    for layer in item['layers']:
                        simulate(layer,calendars,times)
                    assert times.max()<=122880
                    item['runs'].append(times.tolist())
            for item in current:
                item.pop('layers')
                item['pilot'] = item['runs'][:4]
                item['runs'] = item['runs'][4:]
                score = np.sum(item['pilot'],axis=0)[:,0]
                item['control'] = int(np.argmin(score[:5]))
                item['chosen'] = int(np.argmin(score[:6]))
                estimates = np.sum(item['pilot'],axis=0)[:,[0,4,5]]
                item['best_five'] = list(map(int,np.unravel_index(estimates[:5].argmin(),(5,3))))
                item['best_six'] = list(map(int,np.unravel_index(estimates[:6].argmin(),(6,3))))
                elapsed = np.sum(item['pilot'],axis=0)[:,7]
                item['frame_five'] = int(np.argmin(elapsed[:5]))
                item['frame_six'] = int(np.argmin(elapsed[:6]))
            audits.append(dict(size=size,draw=draw,totals=totals))
            print('Checked',size,draw,len(current),flush=True)
    report(results)
    return dict(verified=True,policies=POLICIES,clocks=['selective','reservation','local_x4','feedback_x5','ready','chain','frame','overlap','immediate_parallel'],records=results,audits=audits)


def report(records):
    for name in ['distance','ising','qft','reed','prefix','fenwick','occupation']:
        group = [record for record in records if record['family'].startswith(name)]
        pairs = np.asarray([row['traffic'] for row in group])
        duration = np.asarray([row['runs'] for row in group]).mean(1)[:,:,0]
        print(name,len(group),'pairs',np.round(100*(1-pairs[:,5:6]/pairs).mean(0),1),
              'time',np.round(100*(1-duration[:,5:6]/duration).mean(0),1))
        baseline = np.array([row[item['control']] for row,item in zip(duration,group)])
        chosen = np.array([row[item['chosen']] for row,item in zip(duration,group)])
        time = np.asarray([row['runs'] for row in group]).mean(1)
        print('held out',name,round(100*np.mean(1-chosen/baseline),3),'frame relative to ready, chain, barrier',
              np.round(100*np.mean(1-time[:,5,7:8]/time[:,5,4:7],0),2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'phase_service_smoke.json').read_bytes())['verified']
    data = study(mode=='full')
    (OUT/f'phase_service_{mode}.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
