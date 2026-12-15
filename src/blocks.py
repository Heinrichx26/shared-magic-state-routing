"""Compare unrestricted multi-slot transport with the common-quantile construction."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from erasure import thinning
from scaling import counts


OUT = Path(__file__).resolve().parents[1] / 'results'


def path_values(paths, capacity, risk, terminal):
    survival = thinning(capacity, risk)
    values = np.broadcast_to(terminal[:, None], (capacity + 1, len(paths)))
    for step in reversed(range(paths.shape[1] // 2)):
        fresh, ready = paths[:, 2 * step:2 * step + 2].T
        future = survival @ values
        values = np.full_like(future, -np.inf)
        for stock in range(capacity + 1):
            for old in range(stock + 1):
                for used in range(int(fresh.max()) + 1):
                    feasible = (ready >= old + used) & (fresh >= used)
                    for kept in range(capacity + 1):
                        action = np.where(feasible & (fresh >= used + kept), old + used + future[kept], -np.inf)
                        values[stock] = np.maximum(values[stock], action)
    return values


def compare(width, duration, capacity, risk, law, generator):
    size = width + 1
    dimensions = 2 * duration
    paths = np.indices((size,) * dimensions).reshape(dimensions, -1).T
    margins = generator.dirichlet(np.full(size, 1.5), size=dimensions)
    if law == 'balanced':
        margins[:] = counts(width, .5)
    if law == 'repeated':
        margins[:] = np.tile(margins[:2].copy(), (duration, 1))
    terminal = np.r_[0., np.cumsum(np.sort(generator.random(capacity))[::-1])]
    values = path_values(paths, capacity, risk, terminal)
    rows = (paths + size * np.arange(dimensions)).ravel()
    columns = np.repeat(np.arange(len(paths)), dimensions)
    constraints = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(dimensions * size, len(paths)))
    target = margins.ravel()
    oriented = margins.copy()
    oriented[1::2] = oriented[1::2, ::-1].copy()
    cumulative = oriented.cumsum(axis=1)[:, :-1]
    edges = np.unique(np.r_[0., cumulative.ravel(), 1.])
    points = (edges[1:] + edges[:-1]) / 2
    joint = np.stack([np.searchsorted(row, points, side='right') for row in cumulative])
    joint[1::2] = width - joint[1::2]
    indices = np.ravel_multi_index(tuple(joint), (size,) * dimensions)
    plan = np.bincount(indices, weights=np.diff(edges), minlength=len(paths))
    assert np.max(abs(constraints @ plan - target)) < 1e-12
    if law != 'heterogeneous':
        assert np.all(joint[::2] == joint[0]) and np.all(joint[1::2] == joint[1])
    errors = []
    for cost in values:
        result = linprog(cost, A_eq=constraints, b_eq=target, method='highs',
                         options={'primal_feasibility_tolerance':1e-10, 'dual_feasibility_tolerance':1e-10})
        assert result.success
        dual = result.eqlin.marginals
        violation = float(np.max(constraints.T @ dual - cost, initial=0.))
        errors.append(max(float(np.max(abs(constraints @ result.x - target))), violation,
                          abs(float(cost @ plan - result.fun)), abs(float(target @ dual - result.fun))))
    assert max(errors) < 1e-8
    return dict(width=width, slots=duration, capacity=capacity, risk=risk, law=law, paths=len(paths),
                checks=len(errors), worst=max(errors))


def run(full):
    generator = np.random.default_rng(81961)
    sizes = [(1,2), (1,4), (2,2), (2,3), (2,4), (3,2), (3,3), (4,2)] if full else [(1,2),(2,3)]
    rows = [compare(width, duration, capacity, risk, law, generator)
            for width, duration in sizes for capacity in range(width + 1)
            for risk in ([0., .15, .7, 1.] if full else [.15])
            for law in ('balanced','repeated','heterogeneous')]
    checks = sum(row['checks'] for row in rows)
    error = max(row['worst'] for row in rows)
    print('Unrestricted block couplings:', checks, 'maximum discrepancy:', error,
          'largest number of joint paths:', max(row['paths'] for row in rows), flush=True)
    return dict(verified=True, checks=checks, error=error, cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode == 'full':
        assert json.loads((OUT / 'blocks_smoke.json').read_bytes())['verified']
    with threadpool_limits(limits=1):
        result = run(mode == 'full')
    (OUT / f'blocks_{mode}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
