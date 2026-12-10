"""Compare structural reductions with the vertices of the full transportation polytope."""

import argparse
import json
from fractions import Fraction

import numpy as np

from asymmetric_pairs import candidate_couplings, normalized_counts, tree_orders
from bank_transport import transport
from routing import bank_fabric
from telemetry_study import ROOT, costs_for


def all_vertices(left, right):
    rows, columns = normalized_counts(left, right)
    assert min(rows+columns) > 0
    found = set()
    for order in tree_orders(4, 4):
        supply, demand = rows.copy(), columns.copy()
        entries = [0]*16
        for row, column, row_leaf in order:
            mass = supply[row] if row_leaf else demand[column]
            if mass > min(supply[row], demand[column]):
                break
            entries[4*row+column] = mass
            supply[row] -= mass
            demand[column] -= mass
        else:
            assert sum(supply)+sum(demand) == 0
            found.add(tuple(entries))
    return np.array(sorted(found), dtype=np.int64)


def cut_counts(records):
    count = 0
    for case in records:
        for witness in case['certificates']:
            history = witness['cuts']
            previous = None
            for cut in history[:-1]:
                members = frozenset(cut['witness'])
                assert members and Fraction(cut['deficit'])>0
                assert previous is None or members < previous
                previous = members
            assert Fraction(history[-1]['deficit'])==0
            count += len(history)
    return count


def study(scale):
    folder = ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((folder.parent/'smoke/coupling_comparison.json').read_bytes())['complete']
    generator = np.random.default_rng(217907)
    costs, _ = costs_for(bank_fabric(3,2,2,1),2)
    matrices = costs[1:].reshape((-1,16))
    rows=[]
    for index in range(48 if scale=='full' else 3):
        left = (1+generator.multinomial(32,[.25]*4)).tolist()
        right = (1+generator.multinomial(32,[.25]*4)).tolist()
        shared_corners = index%3==0
        if shared_corners:
            middle = int(generator.integers(1,left[1]+left[2]))
            right = [left[0],middle,left[1]+left[2]-middle,left[3]]
        complete = all_vertices(left,right)
        corners = np.stack(list(candidate_couplings(left,right,prune=False))).reshape((-1,16))
        reduced = np.stack(list(candidate_couplings(left,right))).reshape((-1,16))
        expected = [int(transport(matrix,np.array(left),np.array(right))[0]) for matrix in costs[1:]]
        for profiles in [complete,corners,reduced]:
            assert (matrices @ profiles.T).min(axis=1).tolist()==expected
        assert {tuple(vertex) for vertex in reduced} <= {tuple(vertex) for vertex in corners} <= {tuple(vertex) for vertex in complete}
        rows.append(dict(left=left,right=right,matching_corner_design=shared_corners,full_vertices=len(complete),
                         corner_vertices=len(corners),reduced_vertices=len(reduced),checked_groups=len(expected)))
    equal=json.loads((folder/'pair_capacity.json').read_bytes())
    different=json.loads((folder/'asymmetric_pairs.json').read_bytes())
    count=cut_counts(equal['checked']+equal['stress']+different['stress'])
    result=dict(complete=True,seed=217907,full_tree_count=len(tree_orders(4,4)),verified_cuts=count,rows=rows)
    (folder/'coupling_comparison.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print(scale, len(rows), 'laws, full and reduced candidate totals',
          sum(row['full_vertices'] for row in rows),sum(row['reduced_vertices'] for row in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    study(parser.parse_args().scale)
