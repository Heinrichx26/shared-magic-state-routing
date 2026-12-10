"""Evaluate stored-state memory on independent complete compiled workloads."""

import argparse
import json

import numpy as np
from scipy.stats import beta

from buffer_models import models, select
from dispatch_policy import execute
from latency_clock import PAIRS, PERIOD
from latency_layout import load_gz
from latency_paths import ROOT, cohort_dir
from latency_supply import potential
from noisy_memory import channel, failures
from renewal_replay import ready_times


def test_boundaries():
    for distance in (3,5,7):
        for rounds in (1,3):
            ideal=channel(distance,0.,rounds)
            detections,observations=ideal.compile_detector_sampler(seed=49343).sample(128,separate_observables=True)
            assert not detections.any() and not observations.any()
            noisy=channel(distance,.001,rounds)
            model=noisy.detector_error_model(decompose_errors=True)
            assert len(noisy.shortest_graphlike_error())==distance
            assert model.num_observables==2 and model.num_errors>0


def run(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    if full:
        assert json.loads((base/'smoke/noisy_storage_jobs.json').read_bytes())['complete']
    test_boundaries()
    source=cohort_dir('full',spin=True); manifest=json.loads((source/'manifest.json').read_bytes())
    calibration=load_gz(source/'calibration.json.gz'); rows=[]
    shots=4096 if full else 96
    for case in [manifest['rows'][0],manifest['rows'][3]]:
        spec=load_gz(source/(case['stem']+'.routes.json.gz'))
        gaps=np.array(spec['gaps'],np.int64);rules=[np.array(rule,np.int8).reshape(-1,3) for rule in spec['rules']]
        designs={}; ages=[]
        for repeat in range(shots):
            seed=[92118117,int(full),case['case'],repeat]
            draw=np.random.default_rng(seed)
            assignment=int(draw.integers(3)); campaign=int(draw.integers(manifest['campaigns']))
            key=(assignment,campaign)
            if key not in designs:
                estimates=models(np.array(calibration[f'2/{assignment}/{campaign}']))[1]
                designs[key]=select(gaps,rules,estimates)
            pair,policy=designs[key]
            horizon=int(gaps.sum())+PERIOD*(300+8*case['t_count'])
            bits=potential(horizon,[*seed,7139],'synchronous',assignment,manifest['rates'])
            _,_,_,stamps=execute(gaps,policy,ready_times(bits,PERIOD),*PAIRS[pair],PERIOD)
            ages.append(stamps[:,0]-stamps[:,2])
        ages=np.array(ages); all_ages=ages.ravel(); ordering=np.argsort(all_ages,kind='stable')
        values,starts,sizes=np.unique(all_ages[ordering],return_index=True,return_counts=True)
        for distance in (3,5,7):
            faulty=np.zeros(shots,bool); faults=[]
            for age,start,size in zip(values,starts,sizes,strict=True):
                if age==0:
                    continue
                seed=int(np.random.SeedSequence([817758,int(full),distance,int(age),case['case']]).generate_state(1)[0])
                events=failures(distance,.001,int(age),int(size),seed)
                jobs=ordering[start:start+size]//case['t_count']
                faulty[jobs[events]]=True
                faults.append([int(age),int(size),int(events.sum())])
            hits=int(faulty.sum()); risk=.05/6
            upper=float(beta.ppf(1-risk,hits+1,shots-hits)) if hits<shots else 1.
            rows.append(dict(circuit=case['circuit'],distance=distance,shots=shots,events=hits,upper=upper,counts=faults,
                             zero_age=int((ages==0).sum()),mean_exposure=float(ages.sum(axis=1).mean())))
            print(scale,case['circuit'],distance,hits,shots,round(upper,6),flush=True)
    (base/scale/'noisy_storage_jobs.json').write_text(json.dumps(dict(complete=True,physical=.001,rounds_per_step=1,
        confidence=.95,comparisons=6,rows=rows),separators=(',',':'))+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));run(parser.parse_args().scale)
