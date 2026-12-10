"""Independent one-tick Bellman calculation with an explicit buffer transition matrix."""

import argparse
import json
from itertools import product

import numpy as np

from dispatch_policy import controller
from latency_paths import ROOT


def tick_model(gaps, rules, law, period, policy=None):
    states=list(product(range(period+1),repeat=2)); indices={state:key for key,state in enumerate(states)}
    kernel=np.zeros((len(states),len(states)))
    for index,state in enumerate(states):
        for result,prob in enumerate(law):
            following=tuple((0 if result&(1<<site) else period) if remaining==1 else max(0,remaining-1) for site,remaining in enumerate(state))
            kernel[index,indices[following]]+=prob
    history={len(rules):np.zeros(len(states))}; powers={length:np.linalg.matrix_power(kernel,int(length)) for length in set(gaps)|set(gaps+2)}
    for pos in reversed(range(len(rules))):
        immediate=np.full(len(states),np.inf); wait_allowed=np.ones(len(states),bool)
        for index,(left,right) in enumerate(states):
            options=[]
            if left==0 and rules[pos,0]>=0: options.append(0)
            if right==0 and rules[pos,1]>=0: options.append(1)
            if left==right==0 and rules[pos,2]>=2: options.append(rules[pos,2])
            if left==right==0: wait_allowed[index]=False
            if policy is not None and min(left,right)==0:
                action=policy[pos, left if right==0 else period+right]
                if action >= 0:
                    assert action in options
                    options=[action]; wait_allowed[index]=False
                else:
                    options=[]
            for action in options:
                next_pos=pos+1+int(action>=2); delay=2+gaps[next_pos]
                start=(period if action!=1 else left,period if action!=0 else right)
                immediate[index]=min(immediate[index],delay+powers[delay][indices[start]]@history[next_pos])
        value=np.zeros(len(states))
        for _ in range(10000):
            idle=1+kernel@value; updated=np.minimum(np.where(wait_allowed,idle,np.inf),immediate)
            if np.max(np.abs(updated-value))<2.e-12: break
            value=updated
        else: raise ArithmeticError('value iteration did not converge')
        history[pos]=updated
    return float(gaps[0]+powers[gaps[0]][indices[period,period]]@history[0])


def study(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    if full: assert json.loads((base/'smoke/dispatch_validation.json').read_bytes())['passed']
    rows=[]
    for seed in range(24 if full else 3):
        rand=np.random.default_rng([1929731,int(full),seed]); period=(3,5,7,11)[seed%4]; size=4+seed%4
        gaps=rand.integers(0,12,size=size+1); rules=np.array([[0,1,0]]*size,np.int8)
        for index in range(size):
            choice=rand.integers(4)
            if choice==1: rules[index]=[0,-1,0]
            if choice==2: rules[index]=[-1,1,1]
            if choice==3 and index+1<size: rules[index,2]=rand.choice([2,3]); gaps[index+1]=0
        law=np.array([.5,0.,0.,.5]) if seed%5==0 else rand.dirichlet([2,2,2,2]); alternate=rand.dirichlet([2,2,2,2])
        optimal,policy=controller(gaps,rules,law,period); forced=controller(gaps,rules,alternate,period,1,policy)[0]
        measured=[tick_model(gaps,rules,law,period),tick_model(gaps,rules,alternate,period,policy)]
        differences=np.abs(np.array(measured)-[optimal,forced]); assert max(differences)<1.e-7
        rows.append(dict(seed=seed,period=period,fast=[optimal,forced],tick=measured,error=differences.tolist()))
    result=dict(passed=True,comparisons=2*len(rows),max_abs_error=max(max(row['error']) for row in rows),rows=rows)
    (base/scale/'dispatch_validation.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8'); print(scale,result['comparisons'],result['max_abs_error'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('scale',choices=('smoke','full')); study(parser.parse_args().scale)
