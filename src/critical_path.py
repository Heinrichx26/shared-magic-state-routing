"""Reweight wire exchanges by the sensitivity of circuit completion time."""

import numpy as np
from numba import njit

from wire_exchange import exchange, matrix
from design import round_placement, weights


@njit(cache=True)
def sensitivities(costs, offsets, children, smoothing):
    size = len(costs)
    finishes = np.zeros(size)
    for index in range(size):
        finishes[index] += costs[index]
        for point in range(offsets[index], offsets[index+1]):
            child = children[point]
            finishes[child] = max(finishes[child],finishes[index])
    latest = np.full(size, finishes.max())
    for index in range(size-1,-1,-1):
        for point in range(offsets[index],offsets[index+1]):
            child = children[point]
            latest[index] = min(latest[index],latest[child]-costs[child])
    return np.exp(-np.maximum(0.,latest-finishes)/smoothing)


def price(graph, operations, mapped, rates, installed, repeat, smoothing):
    pair, access = matrix(rates,installed,repeat,.05)
    width = len(mapped)
    duration = np.ones(len(operations))
    for index, wires in enumerate(operations):
        first = mapped[wires[0]]
        if len(wires)==2:
            duration[index] = max(1.,pair[first,mapped[wires[1]]])
        elif graph[0][index]<0:
            duration[index] = access[first]
    importance = .1+.9*sensitivities(duration,graph[2],graph[3],smoothing/(1-repeat))
    interactions = np.zeros((width,width))
    injections = np.zeros(width)
    for index,wires in enumerate(operations):
        if len(wires)==2:
            first,second = wires
            interactions[first,second] += importance[index]
            interactions[second,first] += importance[index]
        elif graph[0][index]<0:
            injections[wires[0]] += importance[index]
    return interactions,injections


def refine(graph,operations,initial,installed,rates,repeat,count,smoothing):
    interactions,injections = price(graph,operations,initial,rates,installed,repeat,smoothing)
    pair,access = matrix(rates,installed,repeat,.05)
    groups,_ = exchange(interactions,injections,initial,pair,access)
    membership = np.eye(len(rates))[groups]
    paired = membership.T @ interactions @ membership
    traffic = {(int(first),int(second)):paired[first,second] for first,second in zip(*np.nonzero(np.triu(paired,1)))}
    single,shared,_ = weights(traffic,rates,repeat,.05)
    mask = round_placement(single,shared,count)[0]
    return groups,mask
