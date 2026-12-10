"""Replay native placement snapshots, varying only the law of a fresh delivery batch."""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from bank_transport import transport
from phase_routes import OrientedFabric
from telemetry_study import ROOT


def from_plan(filename, checkout):
    sys.path[:0] = [str(checkout),str(checkout/'.external')]
    from miniflash import Program, physical

    payload = json.loads(gzip.decompress(filename.read_bytes()))
    program = Program.from_dict(payload)
    plan = program.physical_layout
    plan['parking'] = [{int(qubit):pos for qubit,pos in layer.items()} for layer in plan['parking']]
    groups = defaultdict(list)
    for event,qubit,channel,dagger,*_ in sorted(plan['injections']):
        groups[channel].append((event,qubit,dagger))
    windows = []
    class Monitor(physical._Scheduler):
        def inject(self, channel, events):
            if events:
                windows.append((channel,dict(self.pos),sorted({qubit for _,qubit,_ in events})))
            super().inject(channel,events)

    baseline = plan['runtime_steps']
    scheduler = Monitor(plan,program.num_qubits,program.factory.interval_k if program.factory else 0)
    reconstructed = scheduler.run(groups)
    assert reconstructed['runtime_steps'] == baseline and not physical.check(program)
    buffers = {site['id']:tuple(site['buffer']) for site in scheduler.sites if site['enabled']}
    return scheduler, buffers, windows


def laws(cost, denominator):
    other = denominator-1
    laws_by_bank = {'independent_within': np.array([other**2,other,other,1], dtype=np.int64),
                    'exclusive_within': np.array([denominator-2,1,1,0], dtype=np.int64),
                    'common_within': np.array([other,0,0,1], dtype=np.int64)}
    result = {}
    marginal = Fraction(int(cost[-1,-1]),denominator)
    for law, counts in laws_by_bank.items():
        value,*_ = transport(cost,counts,counts)
        bank = Fraction(int(value),int(counts.sum()))
        product_value = Fraction(int(counts@cost@counts),int(counts.sum())**2)
        assert marginal <= bank <= min(product_value, 2*marginal)
        result[law] = [str(marginal), str(bank), str(product_value)]
    return result


def study(directory,checkout,scale):
    source = json.loads((directory/'physical.json').read_bytes())
    assert source['complete']
    repair = json.loads((directory/'physical_input_repair.json').read_bytes())
    assert repair['complete']
    rows = []
    records = [(record,False) for record in source['rows'] if record['status']=='ok']
    records.extend((record,True) for record in repair['rows'])
    for record,normalized in records:
        if record['factories']!=4:
            continue
        name=record['circuit']
        stem='normalized_adder' if normalized else name.replace('/','_')
        filename=directory/'physical_plans'/(stem+'_'+record['mode']+'_author.json.gz')
        scheduler,buffers,windows=from_plan(filename,checkout)
        geometry_cache={}
        for channel,positions,requested in windows:
            key=tuple(sorted(positions.items())),tuple(requested)
            if key not in geometry_cache:
                fabric=OrientedFabric(scheduler.width,scheduler.height,scheduler.blocked,positions,buffers)
                targets={qubit:1 for qubit in requested}
                ranks=[len(fabric.batch({index for index,on in enumerate(state) if on},targets))
                       for state in product((0,1),repeat=4)]
                cost=np.array(ranks,dtype=np.int64).reshape(4,4)
                geometry_cache[key]=dict(ranks=ranks, rates={str(denom):laws(cost,denom) for denom in (2,90)})
            rows.append(dict(circuit=name,family=record['family'],normalized_input=normalized,mode=record['mode'],channel=channel,
                             requests=len(requested),**geometry_cache[key]))
    result=dict(complete=True,synthetic_bank_output_ids=[[0,1],[2,3]],
                measure='Expected number of distinct pending targets serviceable in one fresh batch at this native boundary.',
                probabilities=['1/2','1/90'], rows=rows)
    (directory/'compiled_banks.json').write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')
    print(scale,len(rows),'checked channel snapshots')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    parser.add_argument('checkout',type=Path)
    options=parser.parse_args()
    directory=ROOT/'results/assessment'/options.scale
    if options.scale=='full':
        assert json.loads((directory.parent/'smoke/compiled_banks.json').read_bytes())['complete']
    study(directory,options.checkout.resolve(),options.scale)
