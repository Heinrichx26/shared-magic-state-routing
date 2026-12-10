"""Paired latency estimates; the resampling unit is an entire calibration campaign."""

import argparse
import json
import math

import numpy as np

from latency_clock import PERIOD
from latency_layout import ROOT, load_gz
from latency_paths import cohort_dir
from latency_supply import SCENARIOS
from runtime_closed_loop import digest


POLICIES = ('product','bank','coverage','default','oracle')


def interval(blocks, repetitions, seed):
    rng = np.random.default_rng(seed)
    groups, campaigns, policies = blocks.shape
    sample = np.zeros((repetitions,policies))
    for group in range(groups):
        indices = rng.integers(campaigns,size=(repetitions,campaigns))
        sample += blocks[group,indices].sum(axis=1)
    return np.quantile(100*(1-sample[:,1]/sample[:,0]),[.025,.975]).tolist()


def summarize(scale, search, spin=False):
    folder=cohort_dir(scale,search,spin);cohort=folder.name
    plan=json.loads((ROOT/'data/latency_design.json').read_bytes()); manifest=json.loads((folder/'manifest.json').read_bytes())
    assert manifest['complete'] and manifest['clock']=='start-indexed-renewal-v2' and manifest['design_sha256']==digest(ROOT/'data/latency_design.json')
    configs=manifest['rows']; campaigns=manifest['campaigns']; repeats=manifest['runs']; deployments=3*campaigns*repeats
    shape=(len(configs),len(SCENARIOS),3,campaigns,len(POLICIES))
    actual=np.zeros((*shape,3),np.int64); population=np.zeros(shape); same=np.zeros(shape[:2],np.int64)
    conditional_error=[]
    for entry in configs:
        case=entry['case']; name=entry['stem']
        for ext,field in [('runs','runs_sha256'),('routes','routes_sha256'),('program','native_sha256')]:
            assert digest(folder/f'{name}.{ext}.json.gz')==entry[field]
        records=load_gz(folder/f'{name}.runs.json.gz'); assert len(records)==len(SCENARIOS)*3*campaigns
        for record in records:
            setting,assignment,campaign=[record[key] for key in ('setting','assignment','campaign')]
            key=(case,setting,assignment,campaign); indices=[record['choices'][policy] for policy in POLICIES]
            observations=np.array(record['outcomes']); expectations=np.array(record['population_steps'])
            assert observations.shape==(repeats,6,3)
            assert np.all(observations[:,:,0]==entry['algorithm_steps']+observations[:,:,1]+2*observations[:,:,2])
            assert expectations[indices[-1]]<=min(expectations)+1e-9
            actual[key]=observations[:,indices,:].sum(axis=0);population[key]=repeats*expectations[indices]
            same[case,setting]+=indices[0]==indices[1]
            conditional_error.extend((observations[:,:,0]-expectations).ravel())
    result=dict(circuits=len(configs),deployments_per_circuit_per_scenario=deployments,
                inventory_checks=sum(entry['inventory_replays'] for entry in configs),
                physical_checks=sum(entry['native_replays'] for entry in configs),scenarios={},circuits_detail=[])
    checks=json.loads((folder/'search_checks.json').read_bytes()) if search else []
    if search:
        for entry,check in zip(configs,checks,strict=True):
            assert check['sha256']==entry['source'] and abs(check['statevector_probability']-check['probability'])<1e-10
    if spin:
        for entry,check in zip(configs,json.loads((folder/'spin_checks.json').read_bytes()),strict=True):
            assert check['sha256']==entry['source'] and abs(check['circuit_x']-check['expected_x'])<1e-10
    for setting,label in enumerate(SCENARIOS):
        times=actual[:,setting,:,:,:,0];blocks=times.sum(0); totals=blocks.sum((0,1)); exact=population[:,setting].sum((0,1,2))
        changes=100*(1-totals/totals[0]); expected_changes=100*(1-exact/exact[0]); bycase=times.sum((1,2))
        calibration_time=PERIOD*6*plan['calibration_per_pair']; suite_saving=float((totals[0]-totals[1])/deployments)
        saving_from_default=float((totals[3]-totals[1])/deployments)
        comparison=dict(total_steps=dict(zip(POLICIES,totals.tolist())),model_steps=dict(zip(POLICIES,exact.tolist())),
                        improvement_pct=dict(zip(POLICIES,changes.tolist())),model_improvement_pct=dict(zip(POLICIES,expected_changes.tolist())),
                        interval_pct=interval(blocks[:,:,:2],plan['bootstrap_resamples'],plan['bootstrap_seed']+setting+100*search),
                        speedup=float(totals[0]/totals[1]),equal_circuit_pct=float(np.mean(100*(1-bycase[:,1]/bycase[:,0]))),
                        suite_saving=suite_saving,calibration_steps=calibration_time,suite_saving_vs_default=saving_from_default,
                        suites_to_recover_cost_vs_uncalibrated_default=math.ceil(calibration_time/saving_from_default) if saving_from_default>0 else None,
                        expected_ceiling_fraction=float(expected_changes[1]/expected_changes[-1]) if expected_changes[-1]>1e-8 else None,
                        decision_agreement=float(np.mean(same[:,setting]/(3*campaigns))),
                        circuit_wins_ties_losses=[int(np.sum(bycase[:,1]<bycase[:,0])),int(np.sum(bycase[:,1]==bycase[:,0])),int(np.sum(bycase[:,1]>bycase[:,0]))])
        metrics=actual[:,setting].sum((0,1,2)); comparison['wait_saving']=int(metrics[0,1]-metrics[1,1]); comparison['batch_time_saving']=int(2*(metrics[0,2]-metrics[1,2]))
        if search:
            probabilities=np.array([row['probability'] for row in checks]); runs=bycase[:,:2]/deployments
            comparison['steps_per_correct_suite']={}
            for overhead in (0,1,11,110):
                attempts=(runs+overhead)/probabilities[:,None]; sums=attempts.sum(axis=0)
                columns=(times[:,:,:,:2]+repeats*overhead)/probabilities[:,None,None,None]
                comparison['steps_per_correct_suite'][str(overhead)]=dict(product=float(sums[0]),bank=float(sums[1]),saving_pct=float(100*(1-sums[1]/sums[0])),interval_pct=interval(columns.sum(0),plan['bootstrap_resamples'],plan['bootstrap_seed']+setting+100))
        if spin:
            per_shot=times[:,:,:,:2].sum((0,1,2))/deployments
            # One shared calibration campaign covers the four circuits.
            fixed_steps=float(totals[3])/deployments
            shots=1024; readout=11
            overhead=len(configs)*readout
            calibrated=calibration_time+shots*(per_shot+overhead)
            fixed=shots*(fixed_steps+overhead)
            comparison['sampling_task']=dict(shots_per_circuit=shots,readout_steps=readout,
                product=float(calibrated[0]),bank=float(calibrated[1]),uncalibrated_fixed=fixed,
                pct_vs_product=float(100*(1-calibrated[1]/calibrated[0])),pct_vs_fixed=float(100*(1-calibrated[1]/fixed)),
                interval_vs_product=interval(blocks[:,:,:2]*shots+repeats*(shots*overhead+calibration_time),plan['bootstrap_resamples'],982451653+setting),
                interval_vs_fixed=interval(np.stack([blocks[:,:,3]*shots+repeats*shots*overhead,blocks[:,:,1]*shots+repeats*(shots*overhead+calibration_time)],axis=-1),plan['bootstrap_resamples'],982451653+setting))
        result['scenarios'][label]=comparison
    for entry in configs:
        case=entry['case']; scenarios={}
        for setting,label in enumerate(SCENARIOS):
            times=actual[case,setting,:,:,:,0]; pooled=times.sum((0,1))/deployments
            scenarios[label]=dict(product=pooled[0],bank=pooled[1],pct=100*(1-pooled[1]/pooled[0]),
                                  interval_pct=interval(times[:,:,:2],plan['bootstrap_resamples'],plan['bootstrap_seed']+setting+100*search))
        result['circuits_detail'].append(dict(name=entry['circuit'],t_count=entry['t_count'],area=entry['area'],scenarios=scenarios))
    result['mean_signed_replay_minus_model_steps_all_pairs']=float(np.mean(conditional_error))
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for label,row in result['scenarios'].items():
        print(cohort,label,f"{row['improvement_pct']['bank']:.3f}%",[round(x,3) for x in row['interval_pct']], 'optimal-room %',round(row['model_improvement_pct']['oracle'],3),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scale',choices=('smoke','full')); group=parser.add_mutually_exclusive_group();group.add_argument('--search',action='store_true');group.add_argument('--spin',action='store_true')
    args=parser.parse_args();summarize(args.scale,args.search,args.spin)
