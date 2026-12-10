"""Reconstruct measurement, calibration and storage comparisons from archived records."""

import json
from fractions import Fraction
from math import comb, exp, expm1, log1p, sqrt

import numpy as np
from scipy.stats import beta, binom

from latency_layout import load_gz
from latency_paths import ROOT


def verify_workload(base):
    def load(name):
        record=json.loads((base/(name+'.json')).read_bytes())
        assert record['complete']
        return record

    jobs=load('interleaved_shots'); deadlines=jobs['deadline']; quota=3*8192; horizon=5*quota
    assert deadlines['steps']==11*horizon+16
    expected=6*exp((4/sqrt(quota))*quota+horizon*log1p(5/24*expm1(-4/sqrt(quota))))
    assert np.isclose(deadlines['a_failure'],expected,atol=0,rtol=1.e-12)
    expected=exp(-2*(horizon+1)*(9*quota/(horizon+1)-7/4)**2/9)
    assert np.isclose(deadlines['b_success'],expected,atol=0,rtol=1.e-12)
    for row in jobs['records']:
        values=np.array(row['runs']); assert values.shape==(64,2,3)
        pct=100*(1-values[:,0,0].sum()/values[:,1,0].sum())
        assert abs(pct-row['reduction_pct'])<1.e-10
        assert np.all(values[:,:,0]>=11*values[:,:,1]) and np.all(values[:,:,0]<=11*values[:,:,1]+5+row['readout'])
    assert len(jobs['records'])==54 and jobs['two_patch_interface']['maxflow_checks']==378
    persistence=load('persistent_jobs'); masses=list(map(Fraction,persistence['right_rank_masses']))
    for row in persistence['bounds']:
        prob=Fraction(str(row['persistence'])); scale=row['quota']; hold=1/(1-float(prob)); step=-expm1(-row['stake'])
        decay=(5/24*step-hold*step**2)/(1+hold*step)
        upper=np.log(6)+log1p(hold*step)-log1p(-hold*step)+row['stake']*scale+5*scale*log1p(-decay)
        assert abs(row['log_a_failure']-min(0.,upper))<1.e-7
        record=row['b_success']; tilt=Fraction(record['tilt']); vector=list(map(Fraction,record['vector']))
        majorant=Fraction(record['majorant']); initial=Fraction(record['initial']); assert tilt>1 and min(vector)>0
        for index,value in enumerate(vector):
            assert sum((prob*(index==other)+(1-prob)*mass)*tilt**other*vector[other] for other,mass in enumerate(masses))<=majorant*value
        assert initial*min(vector)==sum(mass*tilt**index*vector[index] for index,mass in enumerate(masses))
    continued=next(row for row in persistence['measured'] if row['size']==8192 and row['persistence']==.99)
    times=np.array(continued['durations']); assert round(100*(1-times[:,0].sum()/times[:,1].sum()),2)==6.19
    geometry=load('geometry_records'); records=geometry['cases']
    assert sum(row['epochs'] for row in records)==26186 and len(records)==96
    assert [sum(Fraction(row[key]) for row in records) for key in ('pooled','labelled','synchronized')]==[26377,29201,30424]
    assert sum(Fraction(row['pooled'])<row['labelled'] for row in records)==78
    confidence=load('validation_scores')
    for size,counts in [(1024,(0,15)),(2048,(4,79)),(4096,(45,123)),(8192,(126,128)),(16384,(128,128))]:
        selected=[row for row in confidence['rows'] if row['count']==size]
        assert len(selected)==128 and all(max(row['range_bound'],row['score_bound'])<=row['truth']+1.e-11 for row in selected)
        assert tuple(sum(row[key]>=.2 for row in selected) for key in ('range_bound','score_bound'))==counts
    fit=load('buffer_models'); compiled=base/'dispatch_suite'
    sums=np.zeros((5,3,12,3))
    for case in json.loads((compiled/'manifest.json').read_bytes())['rows']:
        for record in load_gz(compiled/(case['stem']+'.json.gz')):
            sums[record['setting'],record['assignment'],record['campaign']]+=np.array(record['means'])[[4,6,7]]
    aggregate=np.array(fit['aggregate']); assert np.allclose(sums,aggregate[:,:,:,:3],atol=1.e-7,rtol=0)
    assert np.all(aggregate[:,:,:,2:3]<=aggregate+1.e-6)
    means=aggregate.mean(axis=(1,2)); full_sync=100*(1-means[2]/means[2,0]); assert round(full_sync[4],4)==.8778
    assert round(full_sync[2],4)==.8781 and len(fit['cases'])==31
    transfer=load('domain_transfer'); assert transfer['circuits']==31 and transfer['campaigns']==48
    for row in transfer['rows']:
        times=np.array(row['totals']); assert times.shape==(3,48,6) and np.all(times[:,:,-1:]<=times+1.e-6)
        means=times.mean(axis=(0,1)); assert np.allclose(100*(1-means/means[0]),row['pct'])
        if len(set(row['rates']))>1:
            assert means[3]<means[0]<means[2]
    rates={}
    for entry in load('storage_channel')['models']:
        sites=entry['distance']**2; counts=entry['counts']
        assert all(0<=count<=comb(sites,weight)*3**weight for weight,count in enumerate(counts))
        for row in entry['rates']:
            noise=row['physical']; lower=sum(count*(noise/3)**weight*(1-noise)**(sites-weight) for weight,count in enumerate(counts))
            assert np.isclose(lower+binom.sf(len(counts)-1,sites,noise),row['upper_round'],atol=1.e-17,rtol=0)
        rates[entry['distance']]=entry['rates'][0]['upper_round']
    storage=load('storage_execution')
    for row in storage['cohorts']:
        times=np.array(row['counts']); assert times.shape==(288,3,4)
        for index,distance in enumerate((3,5),1):
            assert rates[distance]*row['rounds']*row['limits'][index-1]*row['gates']<=storage['budget']
            assert times[:,index,2].max()<=row['limits'][index-1]
        assert np.allclose(times.mean(axis=0),row['mean'])
    memory=load('noisy_storage_jobs'); assert memory['comparisons']==len(memory['rows'])==6
    for row in memory['rows']:
        gate_count=14 if row['circuit'].endswith('4_2') else 120
        assert row['zero_age']+sum(count for _,count,_ in row['counts'])==row['shots']*gate_count
        age_faults=sum(events for _,_,events in row['counts'])
        assert row['events']<=age_faults<=row['events']*gate_count
        assert abs(row['upper']-beta.ppf(1-.05/6,row['events']+1,row['shots']-row['events']))<1.e-12
    return dict(paired_gradient_cells=len(jobs['records']),geometry_schedules=len(records),validation_trials=len(confidence['rows']),
                buffered_circuits=len(fit['cases']),storage_distance_comparisons=len(memory['rows']),deadline_steps=deadlines['steps'],
                markov_deadlines=len(persistence['bounds']),heterogeneous_transfer_profiles=len(transfer['rows']))


if __name__=='__main__':
    print(verify_workload(ROOT/'results/assessment/full'))
