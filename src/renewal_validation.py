"""Check exact means against an independently sampled, event-driven inventory."""

import argparse
import json
import numpy as np

from latency_clock import renewal_check, renewal_dispatch, unit_checks
from latency_expectation import analytic_checks, mean_time
from latency_paths import ROOT


def validate(scale):
    base = ROOT/'results/assessment'
    if scale == 'full':
        assert json.loads((base/'smoke/renewal_validation.json').read_bytes())['passed']
    unit_checks(); analytic_checks()
    trials = 4096 if scale=='full' else 256
    cases = [([0,0], [[0,1,0]]), ([0,0,0], [[0,1,2],[0,1,0]]),
             ([0,0,0], [[0,1,0],[0,1,0]]), ([13,0,21,0,1,8], [[0,-1,0],[0,1,0],[-1,1,1],[0,1,0],[0,1,1]])]
    laws = [[.25,.25,.25,.25], [.375,.125,.125,.375], [.5,0,0,.5], [.14,.09,.24,.53]]
    rows = []
    for design, (gaps, rules) in enumerate(cases):
        gaps, rules = np.array(gaps,np.int64), np.array(rules,np.int8)
        for setting, law in enumerate(laws):
            mass = np.array(law); mean = mean_time(gaps,rules,mass,11)
            samples = []
            for trial in range(trials):
                seed = [1262031, int(scale=='full'), design, setting, trial]
                result = renewal_dispatch(gaps,rules,mass,seed)
                if trial<32:
                    renewal_check(gaps,rules,mass,seed,result)
                samples.append(result[0])
            observed = float(np.mean(samples)); standard_error = float(np.std(samples,ddof=1)/np.sqrt(trials))
            assert abs(observed-mean) <= 5*standard_error+1e-10, (design,setting,mean,observed,standard_error)
            rows.append(dict(case=design,mass=law,exact=mean,replicates=trials,replay=observed,se=standard_error))
    output = dict(passed=True,comparisons=rows,max_abs_z=max(abs(row['exact']-row['replay'])/row['se'] for row in rows))
    (base/scale/'renewal_validation.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(scale, len(rows), 'independent comparisons; maximum standardized difference', round(output['max_abs_z'],3))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('scale',choices=('smoke','full')); validate(parser.parse_args().scale)
