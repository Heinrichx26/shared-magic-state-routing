"""Compare conditional and pooled records on the same open scheduler traces."""

import argparse
import json
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from bank_transport import transport
from flat_capacity import rational_vector
from latency_paths import ROOT


def pooled_minimum(cost, joint):
    states, rows, columns = cost.shape
    labels = np.indices(cost.shape).reshape(3, -1)
    constraints = np.vstack([np.eye(size, dtype=np.int64)[label].T
                             for size, label in zip((states, rows, columns), labels, strict=True)])
    marginal = np.concatenate([joint.sum(axis=axes) for axes in ((1, 2), (0, 2), (0, 1))])
    coefficients = cost.ravel()
    result = linprog(coefficients, A_eq=constraints, b_eq=marginal, bounds=(0, None), method='highs')
    if not result.success:
        raise ArithmeticError(result.message)
    primal, primal_den = rational_vector(result.x)
    dual, dual_den = rational_vector(result.eqlin.marginals)
    assert min(primal) >= 0 and np.array_equal(constraints @ primal, marginal * primal_den)
    assert np.all(constraints.T @ dual <= coefficients * dual_den)
    value = Fraction(int(primal @ coefficients), primal_den)
    assert value == Fraction(int(dual @ marginal), dual_den)
    return value


def run(scale):
    base = ROOT / 'results/assessment'
    if scale == 'full':
        assert json.loads((base / 'smoke/geometry_records.json').read_bytes())['complete']
    traces = json.loads((base / 'full/trace_ports.json').read_bytes())['rows']
    cases = []
    for trace in traces if scale == 'full' else traces[::32]:
        strata = trace['strata']
        cost = np.array([item['ranks'] for item in strata], np.int64).reshape(-1, 4, 4)
        joint = np.array([item['counts'] for item in strata], np.int64).reshape(-1, 4, 4)
        pooled = pooled_minimum(cost, joint)
        labelled = sum(int(transport(table, counts.sum(1), counts.sum(0))[0])
                       for table, counts in zip(cost, joint, strict=True))
        synchronized = int(np.sum(cost * joint))
        assert 0 <= pooled <= labelled <= synchronized and trace['limits'][1:] == [labelled, synchronized]
        cases.append(dict(circuit=trace['circuit'], mode=trace['mode'], seed=trace['seed'], epochs=trace['cycles'],
                          geometries=len(strata), pooled=str(pooled), labelled=labelled, synchronized=synchronized))
    totals = {key: str(sum(Fraction(row[key]) for row in cases)) for key in ('pooled', 'labelled', 'synchronized')}
    result = dict(complete=True, cases=cases, totals=totals, strict=sum(Fraction(row['pooled']) < row['labelled'] for row in cases))
    (base / scale / 'geometry_records.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(scale, totals, result['strict'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke', 'full'))
    run(parser.parse_args().scale)
