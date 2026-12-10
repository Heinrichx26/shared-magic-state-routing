"""Frozen-layout, held-out complete-circuit replay from two-site factory records."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from latency_clock import PAIRS, PERIOD, empty_check, unit_checks
from renewal_replay import ready_times, replay
from latency_expectation import analytic_checks, mean_time
from latency_layout import ROOT, catalogue, load_gz, load_program, physical_audit, source_program, write_gz
from latency_paths import cohort_dir
from latency_supply import SCENARIOS, calibrate, fit, population, potential, protocol_rates


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def pick(values):
    return next(index for index,value in enumerate(values) if value<=min(values)+1.e-9)


def seed(base, split, case, setting, assignment, campaign, repeat=0):
    return [base, int(split=='full'), case,setting,assignment,campaign,repeat]


def cost(gaps,rules,laws):
    return [float(mean_time(gaps,rule,law,PERIOD)) for rule,law in zip(rules,laws,strict=True)]


def study(scale,checkout,compile_inputs=False,search=False,spin=False):
    planfile=ROOT/'data/latency_design.json'; plan=json.loads(planfile.read_bytes()); full=scale=='full'
    base=ROOT/'results/assessment'
    out=cohort_dir(scale,search,spin); out.mkdir(exist_ok=True,parents=True)
    if full:
        smoke=json.loads((cohort_dir('smoke',search,spin)/'manifest.json').read_bytes())
        assert smoke['complete'] and smoke['clock']=='start-indexed-renewal-v2' and smoke['design_sha256']==digest(planfile)
    assert tuple(plan['scenarios'])==SCENARIOS
    if checkout:
        assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==plan['compiler']
        sys.path[:0]=[str(checkout),str(checkout/'.external')]
    assert not compile_inputs or checkout
    unit_checks(); analytic_checks()
    families=json.loads((ROOT/'data/physical_benchmark.json').read_bytes())['cases']
    cases=[(family,name) for family,names in families.items() for name in names if full or name in plan['smoke_circuits']]
    if search:
        cases=[('search',f'search/grover{width}') for width in ([3,4,5,6] if full else [3])]
    if spin:
        cases=[('spin',f'spin/ising_{width}_{depth}') for width,depth in ([(4,2),(4,8),(8,2),(8,8)] if full else [(4,2)])]
    seed_offset=400000000 if spin else 200000000 if search else 0
    rates=protocol_rates(json.loads((base/'full/protocol_yields.json').read_bytes()))
    campaigns=plan['campaigns' if full else 'smoke_campaigns']; runs=plan['test_runs' if full else 'smoke_test_runs']
    population_laws={}; calibration={}; fits={}
    for setting,scenario in enumerate(SCENARIOS):
        for assignment in range(3):
            population_laws[setting,assignment]=population(scenario,assignment,rates)
            for campaign in range(campaigns):
                size=plan['calibration_per_pair']
                bits=potential(6*size,seed(plan['calibration_seed']+seed_offset,scale,0,setting,assignment,campaign),scenario,assignment,rates)
                counts=calibrate(bits,size)
                calibration[f'{setting}/{assignment}/{campaign}']=counts.tolist()
                fits[setting,assignment,campaign]=fit(counts)
    write_gz(out/'calibration.json.gz',calibration)
    manifest=dict(clock='start-indexed-renewal-v2',design_sha256=digest(planfile),commit=plan['compiler'],rates=rates,campaigns=campaigns,
                  runs=runs,complete=False,rows=[],calibration_sha256=digest(out/'calibration.json.gz'))
    with tempfile.TemporaryDirectory(prefix='qst-slot-') as temporary:
        for case,(family,name) in enumerate(cases):
            stem=name.replace('/','_'); native=out/(stem+'.program.json.gz'); design=out/(stem+'.routes.json.gz')
            if compile_inputs:
                program,source_hash=source_program(name,checkout,native,Path(temporary))
                spec=catalogue(program); spec['source_sha256']=source_hash
                write_gz(design,spec)
            else:
                spec=load_gz(design)
                program=load_program(native) if checkout else None
            gaps=np.array(spec['gaps'],np.int64); rules=[np.asarray(rule,np.int8).reshape(-1,3) for rule in spec['rules']]
            duration_count=spec['t_count']; area=spec['area']; audit_count=0; native_count=0; records=[]
            assert duration_count==len(gaps)-1 and sum(gaps)==spec['algorithm_steps']
            horizon=PERIOD*(160+duration_count*4)+int(sum(gaps))
            for setting,scenario in enumerate(SCENARIOS):
                for assignment in range(3):
                    true_cost=cost(gaps,rules,population_laws[setting,assignment]); oracle=pick(true_cost)
                    for campaign in range(campaigns):
                        fitted=fits[setting,assignment,campaign]
                        scores={key:cost(gaps,rules,dist) for key,dist in fitted.items()}
                        choices={key:pick(values) for key,values in scores.items()}
                        choices.update(coverage=pick([row[0] for row in fitted['bank']]),oracle=oracle,default=0)
                        outcomes=[]
                        for repeat in range(runs):
                            bits=potential(horizon,seed(plan['deployment_seed']+seed_offset,scale,case,setting,assignment,campaign,repeat),scenario,assignment,rates)
                            clock=ready_times(bits,PERIOD); values=[]
                            for index,pair in enumerate(PAIRS):
                                end,wait,batches,stamps=replay(gaps,rules[index],clock,*pair)
                                assert end==int(sum(gaps))+2*batches+wait
                                if repeat==0 and (campaign==0 or index in (choices['bank'],choices['product'])):
                                    empty_check(bits,pair,stamps,gaps,rules[index],end); audit_count+=1
                                if repeat==campaign==0 and checkout and (assignment==0 and setting==0 or index in (choices['bank'],choices['product'])):
                                    physical_audit(program,spec,index,stamps,end,wait); native_count+=1
                                values.append([int(end),int(wait),int(batches)])
                            outcomes.append(values)
                        records.append(dict(setting=setting,assignment=assignment,campaign=campaign,choices=choices,
                                            predictions=scores,population_steps=true_cost,outcomes=outcomes))
            target=out/(stem+'.runs.json.gz');write_gz(target,records)
            manifest['rows'].append(dict(case=case,circuit=name,family=family,area=area,t_count=duration_count,
                                         algorithm_steps=spec['algorithm_steps'],stem=stem,source=spec['source_sha256'],
                                         native_sha256=digest(native),routes_sha256=digest(design),runs_sha256=digest(target),
                                         inventory_replays=audit_count,native_replays=native_count))
            print(scale,name,'injections',duration_count,'calibrations',len(records),'checker',native_count,flush=True)
    manifest['complete']=True
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=('smoke','full'));parser.add_argument('--checkout',type=Path)
    parser.add_argument('--compile-inputs',action='store_true'); group=parser.add_mutually_exclusive_group();group.add_argument('--search',action='store_true');group.add_argument('--spin',action='store_true'); options=parser.parse_args()
    study(options.scale,options.checkout.resolve() if options.checkout else None,options.compile_inputs,options.search,options.spin)
