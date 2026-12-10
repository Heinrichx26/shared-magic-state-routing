"""Compare two explicit couplings with the full transport dual and stress larger port sets."""

import argparse
import json
from fractions import Fraction
from time import perf_counter

import numpy as np

from bank_transport import transport
from compiler_layouts import parse_layout, projected_fabric
from pair_extremes import extremal_laws, pair_capacity
from routing import bank_fabric
from telemetry_study import ROOT,costs_for


def study(scale):
    full = scale == 'full'
    directory = ROOT/'results/assessment'/scale
    if full:
        assert json.loads((directory.parent/'smoke/pair_capacity.json').read_bytes())['complete']
    _, tiles, patches, regions = parse_layout(ROOT/'data/compiler_layouts/core4by4layout.txt')
    compiler, _ = projected_fabric(tiles, patches, regions)
    fabrics = [('public_core',compiler,[1]*len(patches)),
               ('separated',bank_fabric(3,2,2,0),[1,2,1,3,1,2]),
               ('one_bridge',bank_fabric(3,2,2,1),[1,2,1,3,1,2])]
    generator = np.random.default_rng(53921)
    totals=[]
    for name, fabric, direction in (fabrics if full else fabrics[:1]):
        costs,_=costs_for(fabric,2)
        for seed in range(30 if full else 2):
            left=generator.multinomial(32,[.25]*4).tolist()
            first=int(generator.integers(1+left[1]+left[2]))
            right=[left[0],first,left[1]+left[2]-first,left[3]]
            coupling_matrices=[item[2] for item in extremal_laws(left,right)]
            rates=[]
            for mask,matrix in enumerate(costs[1:],1):
                exact,*_=transport(matrix,np.array(left,dtype=np.int64),np.array(right,dtype=np.int64))
                assert min(int(np.sum(coupling*matrix)) for coupling in coupling_matrices) == exact
                load=sum(weight for port,weight in enumerate(direction) if mask & (1 << port))
                rates.append(Fraction(int(exact),32*load))
            rate, certificates=pair_capacity(fabric,left,right,direction)
            assert rate == min(rates)
            totals.append(dict(layout=name,checked_groups=len(rates),rate=str(rate),left=left,right=right,
                               profiles=direction,certificates=certificates))
    stress=[]
    for ports in ([8,16,32,64,128] if full else [8]):
        fabric=bank_fabric(ports//2,2,2,1)
        direction=[1]*(ports//2)+[3]*(ports//2)
        start=perf_counter()
        rate,certificates=pair_capacity(fabric,[1,1,1,1],[1,1,1,1],direction)
        stress.append(dict(ports=ports,rate=str(rate),seconds=perf_counter()-start,certificates=certificates))
    (directory/'pair_capacity.json').write_text(json.dumps(dict(complete=True,checked=totals,stress=stress),indent=1)+'\n',encoding='utf-8')
    print('Group comparisons',sum(row['checked_groups'] for row in totals),'largest',stress[-1]['ports'],stress[-1]['rate'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    study(parser.parse_args().scale)
