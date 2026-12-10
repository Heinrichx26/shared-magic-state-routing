"""Evaluate site and dispatch decisions with fresh potential outcomes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from dispatch_policy import audit, controller, execute
from latency_clock import PAIRS, PERIOD
from latency_expectation import mean_time
from latency_layout import load_gz, load_program, physical_audit, write_gz
from latency_paths import ROOT, cohort_dir
from latency_supply import SCENARIOS, fit, population, potential
from renewal_replay import ready_times
from runtime_closed_loop import digest, pick


NAMES = ('fixed_greedy','nominal_adaptive','product_greedy','bank_greedy','product_adaptive',
         'bank_same_site_adaptive','bank_adaptive','known_adaptive')


def study(scale,cohort,checkout):
    full = scale == 'full'
    source = cohort_dir(scale,cohort=='search',cohort=='spin')
    out = source.parent/('dispatch_'+cohort)
    out.mkdir(exist_ok=True)
    if full:
        assert json.loads((ROOT/'results/assessment/smoke'/out.name/'manifest.json').read_bytes())['complete']
    manifest = json.loads((source/'manifest.json').read_bytes())
    assert manifest['complete'] and manifest['clock']=='start-indexed-renewal-v2'
    assert digest(source/'calibration.json.gz') == manifest['calibration_sha256']
    calibrations = load_gz(source/'calibration.json.gz')
    if checkout:
        assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==manifest['commit']
        sys.path[:0] = [str(checkout),str(checkout/'.external')]
    repeats = manifest['runs']; rows=[]
    for entry in manifest['rows']:
        stem = entry['stem']; spec = load_gz(source/(stem+'.routes.json.gz'))
        assert digest(source/(stem+'.routes.json.gz')) == entry['routes_sha256']
        records = load_gz(source/(stem+'.runs.json.gz'))
        program = load_program(source/(stem+'.program.json.gz')) if checkout else None
        gaps = np.array(spec['gaps'],np.int64)
        rules = [np.array(item,np.int8).reshape(-1,3) for item in spec['rules']]
        checks = native = 0; output=[]
        def solve_all(laws,mode=0):
            return [controller(gaps,rule,law,PERIOD,mode) for rule,law in zip(rules,laws,strict=True)]
        nominal = solve_all([np.full(4,.25)]*6)
        nominal_pair = pick([item[0] for item in nominal]); cached = {}
        for record in records:
            setting,assignment,campaign = (record[key] for key in ('setting','assignment','campaign'))
            if (setting,assignment) not in cached:
                laws = population(SCENARIOS[setting],assignment,manifest['rates']); optimal = solve_all(laws)
                ordered = solve_all(laws,2); known = pick([item[0] for item in optimal]); cached[setting,assignment] = laws,optimal,ordered,known
                for law,rule,first,second in zip(laws,rules,optimal,ordered,strict=True):
                    assert abs(second[0]-mean_time(gaps,rule,law,PERIOD)) < 1.e-6 and first[0] <= second[0]+1.e-6
            laws,optimal,ordered,known = cached[setting,assignment]
            estimates = fit(np.array(calibrations[f'{setting}/{assignment}/{campaign}']))
            designs = {name:solve_all(value) for name,value in estimates.items()}
            pg,bg = (record['choices'][key] for key in ('product','bank'))
            pa,ba = (pick([item[0] for item in designs[key]]) for key in ('product','bank'))
            candidates = [(0,ordered),(nominal_pair,nominal),(pg,ordered),(bg,ordered),(pa,designs['product']),
                          (bg,designs['bank']),(ba,designs['bank']),(known,optimal)]
            policies = [(pair,plans[pair][1]) for pair,plans in candidates]
            means = [controller(gaps,rules[pair],laws[pair],PERIOD,1,policy)[0] for pair,policy in policies]
            assert abs(means[-1]-optimal[known][0]) < 1.e-6 and means[-1] <= min(means)+1.e-6
            assert np.allclose(np.array(means)[[0,2,3]],np.array(record['population_steps'])[[0,pg,bg]],atol=1.e-6,rtol=0)
            outcomes = []
            for repeat in range(repeats):
                seed = [712984523,('suite','search','spin').index(cohort),int(full),entry['case'],setting,assignment,campaign,repeat]
                horizon = int(gaps.sum())+PERIOD*(180+5*entry['t_count'])
                bits = potential(horizon,seed,SCENARIOS[setting],assignment,manifest['rates'])
                times = ready_times(bits,PERIOD); observed = []
                for comparison,(pair,policy) in enumerate(policies):
                    end,wait,batches,stamps = execute(gaps,policy,times,*PAIRS[pair],PERIOD)
                    assert end == int(gaps.sum())+wait+2*batches
                    if repeat==0 and campaign==0:
                        audit(bits,PAIRS[pair],gaps,rules[pair],policy,stamps,end,PERIOD); checks+=1
                        if checkout and assignment==0 and comparison in (1,4,6):
                            physical_audit(program,spec,pair,stamps,end,wait); native+=1
                    observed.append(int(end))
                outcomes.append(observed)
            output.append(dict(setting=setting,assignment=assignment,campaign=campaign,pairs=[i for i,_ in policies],means=means,observations=outcomes))
        target = out/(stem+'.json.gz'); write_gz(target,output)
        rows.append(dict(circuit=entry['circuit'],case=entry['case'],stem=stem,sha256=digest(target),audits=checks,physical=native))
        print(scale,cohort,entry['circuit'],len(output),'campaign cells',flush=True)
    result = dict(complete=True,clock=manifest['clock'],source_manifest=digest(source/'manifest.json'),policies=NAMES,
                  campaigns=manifest['campaigns'],repetitions=repeats,rows=rows)
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('scale',choices=('smoke','full'))
    parser.add_argument('cohort',choices=('suite','search','spin'));parser.add_argument('--checkout',type=Path)
    args=parser.parse_args(); study(args.scale,args.cohort,args.checkout.resolve() if args.checkout else None)
