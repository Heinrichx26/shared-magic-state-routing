"""Exact two-state policy evaluation for a gate followed by an injection."""

import argparse
from fractions import Fraction
from itertools import product
import json

from replay import OUT


def policy_value(prob, survival, decisions):
    stay = [[Fraction(),Fraction()] for state in range(2)]
    cost = [Fraction(1),Fraction(1)]
    late = [Fraction(),Fraction()]
    for old, fresh in product(range(2),repeat=2):
        chance = prob if fresh else 1-prob
        if not decisions[2*old+fresh]:
            retained = fresh*survival
            stay[old][1] += chance*retained
            stay[old][0] += chance*(1-retained)
            continue
        for kept, new in product(range(2),repeat=2):
            joint = chance*(survival if kept else 1-survival)*(prob if new else 1-prob)
            physical = new or (kept and fresh and old)
            dedicated = new or (kept and fresh)
            cost[old] += joint*(1 if physical else 1+1/prob)
            if dedicated and not physical:
                late[old] += joint
    reachable = [0,1] if stay[0][1] else [0]
    if len(reachable)==1:
        if stay[0][0]==1:
            return None
        return late[0]/(1-stay[0][0]),cost[0]/(1-stay[0][0])
    determinant = (1-stay[0][0])*(1-stay[1][1])-stay[0][1]*stay[1][0]
    if not determinant:
        return None
    return tuple(((1-stay[1][1])*values[0]+stay[0][1]*values[1])/determinant for values in (late,cost))


def best_mixture(points, budget):
    options = [duration for risk,duration in points if risk<=budget]
    for start,end in product(points,repeat=2):
        if start[0]<budget<end[0]:
            ratio = (budget-start[0])/(end[0]-start[0])
            options.append(start[1]+ratio*(end[1]-start[1]))
    return min(options)


def check(full):
    probabilities = [Fraction(value,20) for value in range(1,20)] if full else [Fraction(1,2)]
    retentions = [Fraction(value,20) for value in range(1,21)]+[Fraction(361,400)] if full else [Fraction(1),Fraction(361,400)]
    samples = []
    for prob,survival in product(probabilities,retentions):
        policies = [policy_value(prob,survival,(False,)+flags) for flags in product((False,True),repeat=3)]
        points = [value for value in policies if value is not None]
        immediate = 2/prob
        safe = 1/(prob*survival)+1+1/prob-survival*(1-prob)
        risk = survival*(1-prob)
        assert (risk,immediate) in points and (0,safe) in points
        for numerator in range(13 if full else 3):
            budget = risk*Fraction(numerator,10 if full else 2)
            optimum = best_mixture(points,budget)
            assert optimum==safe-(safe-immediate)*min(1,budget/risk)
            samples.append([str(item) for item in (prob,survival,budget,optimum)])
    return dict(verified=True,parameter_pairs=len(probabilities)*len(retentions),
                fields=['link','survival','late_budget','minimum_slots'],samples=samples)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'service_frontier_smoke.json').read_bytes())['verified']
    report = check(mode=='full')
    print('Parameter pairs',report['parameter_pairs'],'exact comparisons',len(report['samples']),report['samples'][:3])
    (OUT/f'service_frontier_{mode}.json').write_text(json.dumps(report,separators=(',',':')),encoding='utf-8')
