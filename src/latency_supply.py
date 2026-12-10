"""Partial calibration with two powered sites and blinded spatial assignments."""

import numpy as np

from latency_clock import MATCHINGS, PAIRS


SCENARIOS = ('independent','partial','synchronous','protocol','high_yield')


def protocol_rates(protocol):
    levels = sorted((row['noise'],row['accepted']/row['shots']) for row in protocol['rows'] if row['repetitions']==3)
    assert len(levels)==6
    return [levels[0][1],levels[-1][1]]


def potential(size,seed,scenario,domains,rates):
    generator = np.random.default_rng(seed)
    mean = .9 if scenario=='high_yield' else .5
    bits = generator.random((size,4))<mean
    for pair in MATCHINGS[domains]:
        common = generator.integers(2,size=size)
        if scenario=='protocol':
            probabilities=np.where(common,rates[0],rates[1])
            bits[:,pair]=generator.random((size,2))<probabilities[:,None]
        else:
            fraction={'independent':0.,'partial':.5,'synchronous':1.,'high_yield':.5}[scenario]
            shared=generator.random(size)<fraction
            outcome=generator.random(size)<mean
            for site in pair:
                bits[shared,site]=outcome[shared]
    return bits


def table(first,second,joint):
    joint=np.clip(joint,max(0.,first+second-1),min(first,second))
    return np.maximum(np.array([1-first-second+joint,first-joint,second-joint,joint]),0.)


def population(scenario,domains,rates):
    mean = np.mean(rates) if scenario=='protocol' else .9 if scenario=='high_yield' else .5
    cov = np.var(rates) if scenario=='protocol' else {'independent':0.,'partial':.125,'synchronous':.25,'high_yield':.045}[scenario]
    return [table(mean,mean,mean**2+(cov if pair in MATCHINGS[domains] else 0)) for pair in PAIRS]


def calibrate(bits,n):
    assert len(bits)>=6*n
    counts = []
    for index,(first,second) in enumerate(PAIRS):
        selected = bits[index:6*n:6]
        masks = selected[:,first].astype(int)+2*selected[:,second]
        counts.append(np.bincount(masks,minlength=4))
    return np.asarray(counts)


def fit(counts):
    observations=counts.sum(axis=1)
    assert min(observations)>0
    successes=np.zeros(4); total=np.zeros(4)
    for row, pair in enumerate(PAIRS):
        successes[pair[0]]+=counts[row,1]+counts[row,3]
        successes[pair[1]]+=counts[row,2]+counts[row,3]
        total[list(pair)]+=observations[row]
    means=successes/total
    marginal=[]; banks=[]
    for row,(first,second) in enumerate(PAIRS):
        left,right=means[first],means[second]
        mismatch=(counts[row,1]+counts[row,2])/observations[row]
        marginal.append(table(left,right,left*right))
        banks.append(table(left,right,(left+right-mismatch)/2))
    return {'product':marginal,'bank':banks}
