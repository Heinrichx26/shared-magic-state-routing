"""Exact exchange deltas for wire assignments at fixed module occupancy."""

import numpy as np

from design import wait


def matrix(rates, installed, repeat, risk):
    size = len(rates)
    pair = np.zeros((size,size))
    for first in range(size):
        for second in range(first):
            mask = ((installed >> first)&1) + 2*((installed >> second)&1)
            pair[first,second] = pair[second,first] = wait(rates[first],rates[second],repeat,risk,mask)
    return pair,1+(1/np.asarray(rates)-1)/(1-repeat)


def exchange(interactions, injections, initial, pair, access, moves=None):
    groups = np.asarray(initial).copy()
    widths = len(groups)
    modules = len(pair)
    cuts = np.bincount(groups,minlength=modules)
    affinity = interactions @ np.eye(modules)[groups]
    costs = affinity @ pair + injections[:,None]*access[None,:]
    objective = np.sum(affinity*pair[groups])/2 + injections @ access[groups]
    history = [float(objective)]
    for _ in range(moves if moves is not None else widths):
        individual = costs-costs[np.arange(widths),groups,None]
        directed = individual[:,groups]
        delta = directed+directed.T+2*interactions*pair[groups[:,None],groups[None,:]]
        first,second = np.unravel_index(delta.argmin(),delta.shape)
        if delta[first,second] >= -1e-8:
            break
        left,right = groups[first],groups[second]
        changes = interactions[:,first]-interactions[:,second]
        costs += changes[:,None]*(pair[right]-pair[left])[None,:]
        groups[first],groups[second] = right,left
        history.append(history[-1]+float(delta[first,second]))
    assert np.array_equal(np.bincount(groups,minlength=modules),cuts)
    exact = np.sum(interactions*pair[groups[:,None],groups[None,:]])/2 + injections @ access[groups]
    assert abs(exact-history[-1]) < 1e-6
    return groups,history
