"""Joint assignment of link classes and endpoint memories to fixed circuit partitions."""

from itertools import combinations

import numpy as np

from design import wait


class Layout:
    def __init__(self, gates, injections, rates, positions, repeat, risk):
        self.ports = len(rates)
        self.rates = np.asarray(rates)
        self.positions = positions
        self.left, self.right = np.nonzero(np.triu(gates,1))
        self.calls = gates[self.left,self.right]
        self.injections = injections
        classes = np.unique(self.rates)
        assert len(classes)==2
        self.fast = (self.rates == classes[-1]).astype(int)
        self.cost = np.array([[wait(classes[first//2], classes[second//2], repeat, risk,
                                    first%2+2*(second%2)) for second in range(4)] for first in range(4)])
        self.access = np.array([1+(1/rate-1)/(1-repeat) for rate in classes])
        self.count = 0

    def evaluate(self, points):
        quality, memory = np.split(points, 2, axis=1)
        assert np.all(quality.sum(axis=1)==self.fast.sum()) and np.all(memory.sum(axis=1)==self.positions)
        labels = 2*quality+memory
        self.count += len(points)
        pair_cost = self.cost[labels[:,self.left], labels[:,self.right]]
        return (pair_cost*self.calls).sum(axis=1)+(self.access[quality]*self.injections).sum(axis=1)

    def realize(self, point):
        quality, memory = np.split(point,2)
        mapping = np.empty(self.ports,dtype=int)
        for label in (0,1):
            mapping[quality==label] = np.flatnonzero(self.fast==label)
        assert np.array_equal(np.sort(mapping),np.arange(self.ports))
        mask = sum(1 << int(port) for port in mapping[memory>0])
        assert mask.bit_count()==self.positions
        return mapping,mask

    def initial(self, mask):
        return np.r_[self.fast,[int(mask)>>port & 1 for port in range(self.ports)]]

    def seeds(self, point, memory=True):
        demand = self.injections+np.bincount(np.r_[self.left,self.right], weights=np.tile(self.calls,2),minlength=self.ports)
        ordered = np.argsort(-demand,kind='stable')
        fast = np.zeros(self.ports, dtype=int)
        fast[ordered[:self.fast.sum()]] = 1
        other = np.zeros_like(fast)
        other[ordered[self.fast.sum():self.fast.sum()+self.positions]] = 1
        candidates = np.array([point, np.r_[fast,point[self.ports:]]])
        if memory:
            candidates = np.vstack((candidates,np.r_[fast,other]))
        return candidates

    def improve(self, point, budget, memory=True):
        start = self.count
        candidates = self.seeds(point,memory)
        scores = self.evaluate(candidates)
        current = candidates[scores.argmin()].copy()
        score = scores.min()
        while self.count-start < budget:
            choices = []
            for offset in ([0,self.ports] if memory else [0]):
                part = current[offset:offset+self.ports]
                for source in np.flatnonzero(part):
                    for target in np.flatnonzero(1-part):
                        choices.append((offset+source,offset+target))
            if memory:
                for first in np.flatnonzero(current[:self.ports] & (1-current[self.ports:])):
                    for second in np.flatnonzero((1-current[:self.ports]) & current[self.ports:]):
                        choices.append((first,second+self.ports))
            edges = np.array(choices[:budget-self.count+start])
            if not len(edges):
                break
            points = np.tile(current,(len(edges),1))
            points[np.arange(len(edges)),edges[:,0]] = 0
            points[np.arange(len(edges)),edges[:,1]] = 1
            swap = (edges[:,0] < self.ports) & (edges[:,1] >= self.ports)
            points[swap,edges[swap,1]] = 0
            points[swap,edges[swap,0]+self.ports] = 1
            points[swap,edges[swap,1]-self.ports] = 1
            costs = self.evaluate(points)
            best = costs.argmin()
            if costs[best] >= score-1e-8:
                break
            current, score = points[best], costs[best]
        return current

    def exhaustive(self):
        def patterns(total):
            result = []
            for chosen in combinations(range(self.ports), total):
                item = np.zeros(self.ports, dtype=int)
                item[list(chosen)] = 1
                result.append(item)
            return np.array(result)
        quality = patterns(self.fast.sum())
        memory = patterns(self.positions)
        points = np.hstack((np.repeat(quality,len(memory),axis=0), np.tile(memory,(len(quality),1))))
        costs = self.evaluate(points)
        return points[costs.argmin()], float(costs.min()), len(points)
