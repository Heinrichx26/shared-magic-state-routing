"""Time repeated measurements under persistent supply and evaluate uniform deadline bounds."""

import argparse
import json
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize_scalar

from interleaved_shots import schedule
from telemetry_study import ROOT, costs_for, instance


def failure_log(multiple, epochs, persistence):
    envelope=1/(1-persistence); rate=5/24
    def objective(stake):
        step=-np.expm1(-stake)
        decrease=(rate*step-step**2*envelope)/(1+step*envelope)
        return np.log(6)+np.log1p(step*envelope)-np.log1p(-step*envelope)+stake*multiple+epochs*np.log1p(-decrease)
    best=minimize_scalar(objective,bounds=(0,-np.log1p(-rate/envelope)),method='bounded',options={'xatol':1.e-13})
    return float(best.x),float(min(0.,objective(best.x)))


def success_log(multiple,epochs,persistence,masses):
    ranks=np.arange(len(masses)); distribution=np.array([float(mass) for mass in masses]); prob=float(persistence)
    def upper(weight):
        power=np.exp(weight*ranks); vector=np.sqrt(power*distribution)
        symmetric=prob*np.diag(power)+(1-prob)*np.outer(vector,vector)
        return np.log(distribution@power)+(epochs-1)*np.log(np.linalg.eigvalsh(symmetric)[-1])-weight*9*multiple
    weight=minimize_scalar(upper,bounds=(0,.2),method='bounded',options={'xatol':1.e-11}).x
    tilt=Fraction(round(np.exp(weight)*10**9),10**9)
    factor=[tilt**int(rank) for rank in ranks]
    kernel=[[(persistence*int(left==right)+(1-persistence)*mass)*power for right,(mass,power) in enumerate(zip(masses,factor,strict=True))]
            for left in ranks]
    eigen,vectors=np.linalg.eig(np.array(kernel,dtype=float)); vector=np.abs(vectors[:,np.argmax(eigen.real)].real)
    rational=[Fraction(max(1,round(10**9*value/vector.max())),10**9) for value in vector]
    majorant=max(sum(elem*value for elem,value in zip(row,rational,strict=True))/rational[index] for index,row in enumerate(kernel))
    initial=sum(mass*power*value for mass,power,value in zip(masses,factor,rational,strict=True))/min(rational)
    log_bound=np.log(float(initial))+(epochs-1)*np.log(float(majorant))-9*multiple*np.log(float(tilt))
    return dict(tilt=str(tilt),vector=list(map(str,rational)),majorant=str(majorant),initial=str(initial),log_upper=float(min(0.,log_bound)))


def run(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    if full:
        assert json.loads((base/'smoke/persistent_jobs.json').read_bytes())['complete']
    source=json.loads((base/'full/decision_queues.json').read_bytes())
    circuits=json.loads((base/'full/gradient_task.json').read_bytes())['circuits']
    gaps=np.array([row['local_cliffords'] for row in circuits]); fabric,split,demand=instance('two1')
    cost,patterns=costs_for(fabric,split); index={tuple(bits):number for number,bits in enumerate(patterns)}
    ranks=[]
    for name in ('certified','product_tie'):
        active=np.isin(np.arange(6),source['sites'][name]); columns=[index[tuple(bits*active)] for bits in patterns]
        ranks.append(np.ascontiguousarray(cost.reshape(len(cost),-1)[:,columns]))
    weights=np.array(source['coupling_weights']['bottleneck'],np.int64); cut=sum(1<<port for port in source['cut_ports'])
    masses=[Fraction(int(weights[ranks[1][cut]==value].sum()),int(weights.sum())) for value in range(4)]
    assert sum(masses)==1 and sum(value*mass for value,mass in enumerate(masses))==Fraction(7,4)
    entries=[]; bounds=[]
    for persistence in (0.,.5,.9,.99):
        for size in ([256,8192] if full else [32]):
            durations=[]; epochs=[]; budget=35*size+8000; demand_array=np.array(demand,np.int64)
            for repeat in range(64 if full else 4):
                rng=np.random.default_rng([773491,int(full),size,round(100*persistence),repeat])
                fresh=np.searchsorted(weights.cumsum(),rng.integers(weights.sum(),size=budget),side='right')
                refresh=rng.random(budget)>=persistence;refresh[0]=True
                supply=fresh[np.maximum.accumulate(np.where(refresh,np.arange(budget),0))]
                times=[schedule(rank,supply,size*demand_array,gaps,2,11,11,2,1,0) for rank in ranks]
                durations.append([item[0] for item in times]);epochs.append([item[1] for item in times])
            array=np.array(durations); reduction=100*(1-array[:,0].sum()/array[:,1].sum())
            entries.append(dict(size=size,persistence=persistence,durations=durations,epochs=epochs,
                                reduction=reduction,mean=array.mean(axis=0).tolist()))
            print(scale,size,persistence,round(reduction,4),flush=True)
        for size in ([8192,131072,1048576] if full else [8192]):
            multiple=3*size; count=5*multiple; stake,lower=failure_log(multiple,count,persistence)
            right=success_log(multiple,count+1,Fraction(str(persistence)),masses)
            bounds.append(dict(size=size,quota=multiple,persistence=persistence,deadline=11*count+16,
                               stake=stake,log_a_failure=lower,b_success=right))
    (base/scale/'persistent_jobs.json').write_text(json.dumps(dict(complete=True,right_rank_masses=list(map(str,masses)),
        measured=entries,bounds=bounds),separators=(',',':'))+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));run(parser.parse_args().scale)
