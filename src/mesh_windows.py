"""Place fixed-site rotations between the Hadamards that bound their valid use."""

from heapq import heappop,heappush
from itertools import product
import numpy as np


def windows(work,owner,lookahead):
    width = len(owner)
    jobs = []
    for first,last,cost in work:
        site = owner[first if first>=0 else last]
        left = max(1,first+1,last-lookahead+1 if last<width else 1)
        right = min(last,width-1)
        assert left<=right
        jobs.append((site,left,right,cost))
    return jobs


def capacity(jobs,limit,weighted=False):
    demands = np.zeros((limit+1,limit+1),np.int64)
    for site in sorted({item[0] for item in jobs}):
        exact = np.zeros_like(demands)
        for host,left,right,cost in jobs:
            if site==host:
                exact[left,right] += cost if weighted else 1
        interval = exact[::-1].cumsum(0)[::-1].cumsum(1)
        np.maximum(demands,interval,out=demands)
    prefix = np.zeros(limit+1,np.int64)
    for right in range(1,limit+1):
        prefix[right] = np.max(prefix[:right]+demands[1:right+1,right])
    return np.diff(prefix,prepend=0).tolist()


def assign(jobs,limit):
    slots = capacity(jobs,limit)
    schedule = [0]*len(jobs)
    for site in sorted({item[0] for item in jobs}):
        arrivals = [[] for step in range(limit+1)]
        for index,(host,left,right,cost) in enumerate(jobs):
            if host==site:
                arrivals[left].append((right,-cost,index))
        ready = []
        for step in range(1,limit+1):
            for item in arrivals[step]:
                heappush(ready,item)
            for token in range(min(slots[step],len(ready))):
                right,negative,index = heappop(ready)
                assert step<=right
                schedule[index] = step
        assert not ready
    return schedule,sum(slots)


def load_map(jobs,solution,size,limit):
    load = [[0]*size for step in range(limit+1)]
    for (site,left,right,cost),step in zip(jobs,solution,strict=True):
        assert left<=step<=right
        load[step][site] += cost
    return load


def list_schedule(jobs,size,limit):
    load = [[0]*size for step in range(limit+1)]
    peak = [0]*(limit+1)
    schedule = [0]*len(jobs)
    for index in sorted(range(len(jobs)),key=lambda item:(jobs[item][2]-jobs[item][1],-jobs[item][3],item)):
        site,left,right,cost = jobs[index]
        choice = min(range(left,right+1),key=lambda step:(max(0,load[step][site]+cost-peak[step]),load[step][site],step))
        schedule[index] = choice
        load[choice][site] += cost
        peak[choice] = max(peak[choice],load[choice][site])
    return schedule


def refine(jobs,solution,size,limit):
    plan = list(solution)
    load = load_map(jobs,plan,size,limit)
    peaks = list(map(max,load))
    order = sorted(range(len(jobs)),key=lambda index:(-jobs[index][3],index))
    for repeat in range(4):
        changed = False
        for index in order:
            site,left,right,cost = jobs[index]
            original = plan[index]
            load[original][site] -= cost
            peaks[original] = max(load[original])
            target = min(range(left,right+1),key=lambda step:(max(0,load[step][site]+cost-peaks[step]),
                                                            load[step][site],step!=original,step))
            load[target][site] += cost
            peaks[target] = max(peaks[target],load[target][site])
            changed |= target!=original
            plan[index] = target
        if not changed:
            break
    return plan


def schedules(work,owner,limit,size):
    stages = len(owner)-1
    jobs = windows(work,owner,limit)
    latest = [right if last<len(owner) else left for (site,left,right,cost),(first,last,length) in zip(jobs,work,strict=True)]
    midpoint = [(left+right)//2 for site,left,right,cost in jobs]
    greedy = list_schedule(jobs,size,stages)
    planned = [0]*len(jobs)
    bound = 0
    certificates = []
    for large in (False,True):
        indices = [index for index,job in enumerate(jobs) if (job[-1]>3)==large]
        subset = [jobs[index] for index in indices]
        allocation,number = assign(subset,stages)
        lengths = [item[-1] for item in subset]
        lower,upper = min(lengths),max(lengths)
        bound += number*upper
        certificates.append([number,lower,upper])
        for index,step in zip(indices,allocation,strict=True):
            planned[index] = step
    minimum = sum(capacity(jobs,stages,True))
    candidates = dict(latest=latest,midpoint=midpoint,list=greedy,list_plus=refine(jobs,greedy,size,stages),
                      interval=planned,interval_plus=refine(jobs,planned,size,stages))
    scores = {key:sum(map(max,load_map(jobs,allocation,size,stages))) for key,allocation in candidates.items()}
    assert minimum<=min(scores.values()) and scores['interval_plus']<=scores['interval']<=bound
    assert scores['list_plus']<=scores['list']
    return candidates,dict(lower=minimum,classes=certificates,scores=scores)


def verify_windows(full):
    rng = np.random.default_rng(7)
    checks = 0
    for stages in range(2,6 if full else 4):
        for repeat in range(100 if full else 5):
            size = 2+repeat%3
            jobs = []
            for number in range(1+repeat%7):
                left,right = sorted(map(int,rng.integers(1,stages+1,2)))
                jobs.append((int(rng.integers(size)),left,right,1))
            schedule,total = assign(jobs,stages)
            optimum = min(sum(map(max,load_map(jobs,choice,size,stages))) for choice in
                          product(*(range(left,right+1) for site,left,right,cost in jobs)))
            assert total==optimum==sum(map(max,load_map(jobs,schedule,size,stages)))
            checks += 1
    return checks
