"""Test domain pooling against a gated fit on independently generated heterogeneous layouts."""

import argparse
import json

import numpy as np

from buffer_models import models, select
from dispatch_policy import controller
from latency_analysis import interval
from latency_clock import MATCHINGS, PAIRS, PERIOD
from latency_layout import load_gz
from latency_paths import ROOT, cohort_dir
from latency_supply import fit, table
from runtime_closed_loop import pick


def site_domain(counts):
    probabilities=fit(counts)['product']
    best_score=0.
    chosen=probabilities
    for partition in MATCHINGS:
        candidates=list(probabilities)
        parameters=[]
        for pair in partition:
            entry=PAIRS.index(pair); independent=probabilities[entry]
            left,right=independent[1]+independent[3],independent[2]+independent[3]
            maximum=table(left,right,min(left,right))
            parameters.append((entry,maximum-independent))
        def derivative(fraction):
            return sum(counts[entry] @ (direction/np.maximum(probabilities[entry]+fraction*direction,1.e-15))
                       for entry,direction in parameters)
        if derivative(0.)<=0.:
            continue
        low,high=0.,1.
        for _ in range(38):
            middle=(low+high)/2
            if derivative(middle)>0.:
                low=middle
            else:
                high=middle
        for entry,direction in parameters:
            candidates[entry]=probabilities[entry]+low*direction
        gain=sum(counts[entry] @ np.log(np.maximum(candidates[entry],1.e-15)/np.maximum(probabilities[entry],1.e-15))
                 for entry,_ in parameters)
        score=gain-.5*np.log(counts.sum())-np.log(3)
        if score>best_score:
            best_score=score; chosen=candidates
    return chosen


def run(scale):
    base=ROOT/'results/assessment'; full=scale=='full'
    if full:
        assert json.loads((base/'smoke/domain_transfer.json').read_bytes())['complete']
    source=cohort_dir('full'); manifest=json.loads((source/'manifest.json').read_bytes())
    cases=manifest['rows'] if full else manifest['rows'][:3]
    settings=[(.5,.5,.5,.5),(.35,.45,.55,.65),(.2,.35,.65,.8)]
    rho=.6; repeats=48 if full else 3; results=[]
    for index,rates in enumerate(settings):
        totals=np.zeros((3,repeats,6)); frequencies=np.zeros(3,np.int64)
        records={}
        for assignment,partition in enumerate(MATCHINGS):
            laws=[]
            for pair in PAIRS:
                left,right=(rates[site] for site in pair)
                common=rho*(min(left,right)-left*right) if pair in partition else 0.
                laws.append(table(left,right,left*right+common))
            for repeat in range(repeats):
                generator=np.random.default_rng([146421913,int(full),index,assignment,repeat])
                counts=np.array([generator.multinomial(64,mass) for mass in laws])
                estimates=fit(counts); pooled=models(counts)[1]; proposals=[estimates['product'],estimates['bank'],pooled]
                scores=[sum((row*np.log(np.maximum(mass,1.e-15))).sum() for row,mass in zip(counts,proposal,strict=True))
                        for proposal in proposals]
                penalties=.5*np.log(counts.sum())*np.array([4,10,2])+np.array([0.,0.,np.log(3)])
                chosen=int(np.argmax(scores-penalties)); frequencies[chosen]+=1
                records[assignment,repeat]=laws,[*proposals,site_domain(counts)],chosen
        for case in cases:
            spec=load_gz(source/(case['stem']+'.routes.json.gz'))
            gaps=np.array(spec['gaps'],np.int64); rules=[np.array(rule,np.int8).reshape(-1,3) for rule in spec['rules']]
            optimal={}
            for (assignment,repeat),(laws,proposals,chosen) in records.items():
                if assignment not in optimal:
                    costs=[controller(gaps,rule,law,PERIOD)[0] for rule,law in zip(rules,laws,strict=True)]
                    optimal[assignment]=costs[pick(costs)]
                times=[]
                for proposal in proposals:
                    pair,policy=select(gaps,rules,proposal)
                    times.append(controller(gaps,rules[pair],laws[pair],PERIOD,1,policy)[0])
                assert min(times)>=optimal[assignment]-1.e-6
                totals[assignment,repeat]+=np.array([*times,times[chosen],optimal[assignment]])
        means=totals.mean(axis=(0,1)); pct=100*(1-means/means[0])
        results.append(dict(rates=rates,calibrations=frequencies.tolist(),totals=totals.tolist(),pct=pct.tolist(),
                            intervals=[interval(totals[:,:,[0,column]],10000,5217424+index) for column in range(1,6)]))
        print(rates,frequencies,pct.round(4),flush=True)
    (base/scale/'domain_transfer.json').write_text(json.dumps(dict(complete=True,rho=rho,circuits=len(cases),campaigns=repeats,
        policies=['individual','unpooled_joint','pooled_domain','site_domain','penalized_selection','known'],rows=results),separators=(',',':'))+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scale',choices=('smoke','full'));run(parser.parse_args().scale)
