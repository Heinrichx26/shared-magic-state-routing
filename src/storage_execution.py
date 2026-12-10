"""Time compiled circuits to completion with a pathwise budget for stored-state errors."""

import argparse
import json

import numpy as np
from numba import njit

from buffer_models import models, select
from dispatch_policy import audit, execute
from latency_clock import PAIRS, PERIOD
from latency_layout import load_gz
from latency_paths import ROOT, cohort_dir
from latency_supply import potential
from renewal_replay import ready_times
from runtime_closed_loop import digest


@njit(cache=True)
def bounded_run(gaps, actions, ready, first, second, period, age_limit):
    sites = (first,second)
    starts = np.zeros(2,np.int64)
    position = finish = exposure = largest = expired = 0
    stamps = np.empty((len(actions),4),np.int64)
    while position < len(actions):
        now = finish+gaps[position]
        while True:
            arrivals = np.empty(2,np.int64)
            for lane in range(2):
                while True:
                    if starts[lane] >= len(ready) or ready[starts[lane],sites[lane]] < 0:
                        raise ValueError('extend memory replay')
                    arrivals[lane] = ready[starts[lane],sites[lane]]
                    if arrivals[lane]+age_limit >= now:
                        break
                    starts[lane] = arrivals[lane]+age_limit+1
                    expired += 1
            if min(arrivals)>now:
                now = min(arrivals)
                continue
            state = 0
            if max(arrivals)>now:
                pending = int(arrivals[1]>now)
                state = period-(now-starts[pending])%period+pending*period
            action = actions[position,state]
            if action >= 0:
                break
            now += 1
        amount = 1+int(action>=2)
        for offset in range(amount):
            lane = (action+offset)%2
            age = now-arrivals[lane]
            assert 0<=age<=age_limit
            exposure += age
            largest = max(largest,age)
            stamps[position+offset] = np.array([now,sites[lane],arrivals[lane],action])
            starts[lane] = now
        finish = now+2
        position += amount
    return finish+gaps[-1],exposure,largest,expired,stamps


def check_records(bits, pair, stamps, duration, gaps, rules, limit):
    for site in pair:
        records = stamps[stamps[:,1]==site]
        start = 0
        for decision, _, produced, _ in records:
            while True:
                while not bits[start,site]:
                    start += PERIOD
                success = start+PERIOD
                if success+limit >= decision:
                    break
                start = success+limit+1
            assert success == produced and 0 <= decision-produced <= limit
            start = decision
    position = clock = 0
    while position<len(stamps):
        decision, site, _, action = stamps[position]
        lane = pair.index(site)
        assert decision >= clock+gaps[position] and lane==action%2
        if action>=2:
            assert rules[position,2]==action and gaps[position+1]==0
            assert tuple(stamps[position+1,[0,1]])==(decision,pair[1-lane])
        else:
            assert rules[position,lane]==action
        position += 1+int(action>=2)
        clock = decision+2
    assert duration==clock+gaps[-1]


def run(scale):
    base=ROOT/'results/assessment'
    full=scale=='full'
    if full:
        assert json.loads((base/'smoke/storage_execution.json').read_bytes())['complete']
    channels=json.loads((base/'full/storage_channel.json').read_bytes())['models']
    source=cohort_dir('full',spin=True)
    manifest=json.loads((source/'manifest.json').read_bytes())
    calibration=load_gz(source/'calibration.json.gz')
    budget=.01
    cohorts=[]
    for case in manifest['rows'] if full else manifest['rows'][:1]:
        path=source/(case['stem']+'.routes.json.gz')
        assert digest(path)==case['routes_sha256']
        data=load_gz(path)
        gaps=np.array(data['gaps'],np.int64)
        rules=[np.array(rule,np.int8).reshape(-1,3) for rule in data['rules']]
        for rounds in (1,5) if full else (1,):
            limits=[int(np.floor(budget/(case['t_count']*rounds*channel['rates'][0]['upper_round']))) for channel in channels]
            assert min(limits)>=1
            records=[]
            for assignment in range(3):
                for campaign in range(manifest['campaigns'] if full else 1):
                    joint=models(np.array(calibration[f'2/{assignment}/{campaign}']))[1]
                    pair,policy=select(gaps,rules,joint)
                    for repeat in range(8 if full else 2):
                        seed=[58264117,int(full),case['case'],assignment,campaign,repeat]
                        horizon=gaps.sum()+PERIOD*(300+10*case['t_count'])
                        for attempt in range(4):
                            bits=potential(horizon,seed,'synchronous',assignment,manifest['rates'])
                            ready=ready_times(bits,PERIOD)
                            try:
                                duration,_,_,stamps=execute(gaps,policy,ready,*PAIRS[pair],PERIOD)
                                traces=[bounded_run(gaps,policy,ready,*PAIRS[pair],PERIOD,limit) for limit in limits]
                                break
                            except ValueError as exc:
                                if 'extend' not in str(exc).lower() or attempt==3:
                                    raise
                                horizon*=2
                        if repeat==0:
                            audit(bits,PAIRS[pair],gaps,rules[pair],policy,stamps,duration,PERIOD)
                        ages=stamps[:,0]-stamps[:,2]
                        row=[[int(duration),int(ages.sum()),int(ages.max()),0]]
                        for limit,(elapsed,total,oldest,expired,trace) in zip(limits,traces,strict=True):
                            if repeat==0:
                                check_records(bits,PAIRS[pair],trace,elapsed,gaps,rules[pair],limit)
                            if expired==0:
                                assert np.array_equal(stamps,trace) and elapsed==duration
                            assert total<=case['t_count']*limit
                            row.append([int(elapsed),int(total),int(oldest),int(expired)])
                        records.append(row)
            array=np.array(records)
            summary=dict(circuit=case['circuit'],gates=case['t_count'],rounds=rounds,limits=limits,
                         mean=array.mean(axis=0).tolist(),relative_time=(array[:,:,0].mean(0)/array[:,0,0].mean()).tolist(),
                         counts=records)
            cohorts.append(summary)
            print(case['circuit'],rounds,limits,np.round(summary['relative_time'],4),flush=True)
    (base/scale/'storage_execution.json').write_text(json.dumps(dict(complete=True,budget=budget,physical=.001,
        fields=['duration','age_sum','maximum_age','expirations'],controls=['unlimited','distance_3','distance_5'],cohorts=cohorts),separators=(',',':'))+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=('smoke','full'))
    run(parser.parse_args().scale)
