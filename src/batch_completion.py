"""Online completion of queued injections and deterministic-horizon cut tests."""

import argparse
import json
from fractions import Fraction

import numpy as np
from numba import njit

from routing import route
from telemetry_study import ROOT, costs_for, instance


@njit(cache=True)
def complete(rank, ready, demand, multiple, eta, check_prefix=0, retire=False):
    ports = len(demand)
    delivered = np.zeros(ports, dtype=np.int64)
    history = np.zeros((check_prefix,ports), dtype=np.int64)
    log_weight = np.log(-np.expm1(-eta/demand))
    slope = eta/demand
    priority = np.zeros(ports)
    order = np.zeros(ports,dtype=np.int64)
    for epoch, pattern in enumerate(ready):
        prefix = 0
        for port in range(ports):
            priority[port] = log_weight[port]-slope[port]*delivered[port]
            index = port
            while index > 0 and priority[order[index-1]] < priority[port]:
                order[index] = order[index-1]
                index -= 1
            order[index] = port
        for port in order:
            if retire and delivered[port] >= multiple*demand[port]:
                continue
            expanded = prefix | (1 << port)
            delivered[port] += rank[expanded,pattern]-rank[prefix,pattern]
            prefix = expanded
        if epoch < check_prefix:
            history[epoch] = delivered
        if (delivered >= multiple*demand).all():
            return epoch+1, history
    raise ValueError('extend the supplied epoch sequence')


def service_rates(rank, counts, demand):
    return [Fraction(int(row@counts),int(counts.sum())*sum(int(demand[port]) for port in range(len(demand)) if mask>>port&1))
            for mask,row in enumerate(rank[1:],1)]


def deadline_bound(horizon, lower_rate, demand, multiple, eta):
    minimum = min(demand)
    log_failure = np.log(len(demand)) + eta*multiple + horizon*np.log1p(lower_rate*minimum*np.expm1(-eta/minimum))
    return float(np.exp(min(0.,log_failure)))


def study(scale):
    base = ROOT/'results/assessment'
    if scale == 'full':
        assert json.loads((base/'smoke/batch_completion.json').read_bytes())['complete']
    data = json.loads((base/scale/'decision_queues.json').read_bytes())
    fabric, split, demand = instance('two1')
    cost, patterns = costs_for(fabric,split)
    demand = np.asarray(demand,dtype=np.int64)
    rows, certificates = [], []
    ranks, flags = {}, {}
    for layout, selected in data['sites'].items():
        mask = np.isin(np.arange(len(patterns[0])),selected).astype(np.int64)
        flags[layout] = mask
        index = {tuple(row):pattern for pattern,row in enumerate(patterns)}
        ranks[layout] = np.ascontiguousarray(cost.reshape((len(cost),-1))[:,[index[tuple(row*mask)] for row in patterns]])
    multiples = [32,128,512,2048,8192] if scale == 'full' else [16,64]
    repeats = 512 if scale == 'full' else 8
    validated = 0
    for condition,(law,weights) in enumerate(data['coupling_weights'].items()):
        counts = np.array(weights,np.int64)
        rates = {name:min(service_rates(rank,counts,demand)) for name,rank in ranks.items()}
        assert all(str(rate)==data['exact_rates'][law][name] for name,rate in rates.items())
        for multiple in multiples:
            size = int(np.ceil(12*multiple+2400))
            eta = 4/np.sqrt(multiple)
            times = {name:[] for name in ranks}
            threshold = 5*multiple
            for replicate in range(repeats):
                random = np.random.default_rng([5638419,int(scale=='full'),condition,multiple,replicate])
                ready = np.searchsorted(np.cumsum(counts),random.integers(int(counts.sum()),size=size),side='right')
                for name,rank in ranks.items():
                    short = min(10,multiple) if replicate==0 else 0
                    finish,history = complete(rank,ready,demand,multiple,eta,short)
                    right_mask = sum(1 << port for port in data['cut_ports'])
                    assert rank[right_mask,ready[:finish]].sum() >= multiple*demand[data['cut_ports']].sum()
                    if short:
                        check = np.zeros(len(demand),np.int64)
                        for pattern,total in zip(ready[:short],history,strict=True):
                            priority = np.log(-np.expm1(-eta/demand))-(eta/demand)*check
                            ordering = np.argsort(-priority,kind='stable')
                            ranks_of_weights = np.argsort(ordering)+1
                            delivered,_ = route(*fabric.arguments(),patterns[pattern]*flags[name],len(demand)+1-ranks_of_weights)
                            check += delivered
                            assert np.array_equal(check,total)
                            validated += 1
                    times[name].append(finish)
            first, second = times['certified'], times['product_tie']
            improvement = float(100*(1-np.mean(first)/np.mean(second)))
            rng = np.random.default_rng([36971,condition,multiple])
            resample = rng.integers(repeats,size=(5000,repeats))
            paired = 100*(1-np.asarray(first)[resample].sum(1)/np.asarray(second)[resample].sum(1))
            row = dict(law=law,multiple=multiple,eta=eta,horizon=threshold,times=times,
                       mean_normalized={key:float(np.mean(value)/multiple) for key,value in times.items()},
                       quantiles_normalized={key:(np.quantile(value,[.05,.5,.95])/multiple).tolist() for key,value in times.items()},
                       on_time={key:int(np.sum(np.asarray(value)<=threshold)) for key,value in times.items()},
                       pct=improvement,interval_pct=np.quantile(paired,[.025,.975]).tolist(),
                       a_failure_bound=deadline_bound(threshold,5/24,demand,multiple,eta))
            rows.append(row)
            print(scale,law,multiple,row['mean_normalized'],row['on_time'],round(improvement,3),flush=True)
        for name,rank in ranks.items():
            right_mask = sum(1 << port for port in data['cut_ports'])
            left1 = [0,1,2] if name=='certified' else [0,1,3]
            flags_right = np.array([int(any(pattern[site] for site in left1)) for pattern in patterns],np.int64)
            assert np.array_equal(rank[right_mask],flags_right+patterns[:,4]+patterns[:,5])
            certificates.append(dict(law=law,layout=name,rate=str(rates[name]),right_mean=str(Fraction(int(rank[right_mask]@counts),int(counts.sum())))))
    example = next(row for row in rows if row['law']=='bottleneck' and row['multiple']==multiples[-1])
    right_load = demand[data['cut_ports']].sum()
    right_mean = Fraction(next(row['right_mean'] for row in certificates if row['law']=='bottleneck' and row['layout']=='product_tie'))
    assert right_mean == Fraction(7,4)
    log_b_success = -2*example['horizon']*(right_load*example['multiple']/example['horizon']-float(right_mean))**2/len(data['cut_ports'])**2
    out = dict(complete=True,replicates=repeats,physical_flow_checks=validated,certificates=certificates,
               deadline_example=dict(multiple=example['multiple'],horizon=example['horizon'],a_failure_bound=example['a_failure_bound'],
                                     b_success_bound=float(np.exp(log_b_success))),rows=rows)
    (base/scale/'batch_completion.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=('smoke','full'))
    study(parser.parse_args().scale)
