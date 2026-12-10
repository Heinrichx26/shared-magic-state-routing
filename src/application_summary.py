"""Aggregate paired campaign effects, successful outputs and commissioning payback."""

import argparse
import json
import math

import numpy as np

from latency_analysis import interval
from latency_layout import load_gz
from latency_paths import ROOT,cohort_dir
from latency_supply import SCENARIOS
from runtime_closed_loop import digest


def breakeven(cost,saving):
    return math.ceil(cost/saving) if saving>1.e-8 else None


def summarize(scale):
    base = ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((base.parent/'smoke/application_summary.json').read_bytes())['complete']
    plan=json.loads((ROOT/'data/latency_design.json').read_bytes()); commissioning=6*plan['calibration_per_pair']*11
    output={}
    for group_index,cohort in enumerate(('suite','search','spin')):
        folder=base/('dispatch_'+cohort); manifest=json.loads((folder/'manifest.json').read_bytes()); assert manifest['complete']
        source=cohort_dir(scale,cohort=='search',cohort=='spin'); assert digest(source/'manifest.json')==manifest['source_manifest']
        shape=(len(manifest['rows']),len(SCENARIOS),3,manifest['campaigns'],len(manifest['policies'])); exact=np.zeros(shape); observed=exact.copy()
        for entry in manifest['rows']:
            path=folder/(entry['stem']+'.json.gz'); assert digest(path)==entry['sha256']
            for record in load_gz(path):
                index=(entry['case'],record['setting'],record['assignment'],record['campaign']); exact[index]=record['means'];observed[index]=np.mean(record['observations'],axis=0)
        principal=json.loads((source/'summary.json').read_bytes())['scenarios']; results={}
        probabilities=np.array([record['probability'] for record in json.loads((source/'search_checks.json').read_bytes())]) if cohort=='search' else np.ones(len(manifest['rows']))
        for setting,label in enumerate(SCENARIOS):
            entry={}; seed=7068911+group_index*100+setting
            for metric,readout,shots in ([('circuit',0,1),('correct_output',11,1)] if cohort=='search' else [('circuit',0,1),('measurement_task',11,1024)] if cohort=='spin' else [('circuit',0,1)]):
                scale_by=shots/probabilities if metric=='correct_output' else np.full(len(probabilities),shots)
                exact_block=((exact[:,setting]+readout)*scale_by[:,None,None,None]).sum(0)
                observed_block=((observed[:,setting]+readout)*scale_by[:,None,None,None]).sum(0)
                stats={}
                for name,left,right in [('site_only',3,2),('adaptive_same_site',5,3),('joint_policy',6,2),('information',6,4),('nominal',6,1),('fixed',6,0),('ceiling',7,2)]:
                    model=exact_block[:,:,[right,left]]; sample=observed_block[:,:,[right,left]]
                    model_time=model.mean((0,1));sample_time=sample.mean((0,1));saving=float(model_time[0]-model_time[1]); fee=commissioning if name in ('nominal','fixed') else 0
                    charges=np.array([commissioning if index not in (0,1,7) else 0 for index in (right,left)])
                    stats[name]=dict(model_steps=model_time.tolist(),replay_steps=sample_time.tolist(),model_pct=100*(1-model_time[1]/model_time[0]),
                                     replay_pct=100*(1-sample_time[1]/sample_time[0]),paired_interval=interval(sample,20000,seed),
                                     conditional_model_interval=interval(model,20000,seed),break_even_model=breakeven(fee,saving) if fee else None,
                                     first_job_pct=100*(1-(model_time[1]+charges[1])/(model_time[0]+charges[0])),
                                     first_job_replay_pct=100*(1-(sample_time[1]+charges[1])/(sample_time[0]+charges[0])),
                                     first_job_replay_interval=interval(sample+charges,20000,seed))
                entry[metric]=stats
            p=principal[label]; trials=3*manifest['campaigns']*manifest['repetitions']; fixed_gain=(p['model_steps']['default']-p['model_steps']['bank'])/trials
            entry['placement_alone']=dict(model_saving_per_pass_vs_fixed=fixed_gain,break_even_model=breakeven(commissioning,fixed_gain),
                                         replay_saving_per_pass_vs_fixed=p['suite_saving_vs_default'],break_even_replay=p['suites_to_recover_cost_vs_uncalibrated_default'])
            results[label]=entry
        output[cohort]=results
    (base/'application_summary.json').write_text(json.dumps(dict(complete=True,commissioning_steps=commissioning,cohorts=output),indent=1)+'\n',encoding='utf-8')
    for name,settings in output.items():
        for key in ('partial','synchronous'):
            row=settings[key]['circuit']['information']; print(scale,name,key,round(row['replay_pct'],4),np.round(row['paired_interval'],4))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));summarize(parser.parse_args().scale)
