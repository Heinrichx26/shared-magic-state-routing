"""Logical Pauli errors in a rotated patch with independent data noise and ideal syndrome rounds."""

import argparse
import json
from itertools import combinations, product
from math import comb

import numpy as np
import pymatching
import stim
from scipy.stats import binom

from latency_paths import ROOT


def patch(distance):
    checks = {}
    logical = {}
    for basis in ('x','z'):
        circuit = stim.Circuit.generated('surface_code:rotated_memory_'+basis, distance=distance, rounds=1)
        measurement = next(inst for inst in circuit if inst.name == ('MX' if basis=='x' else 'M'))
        sites = [target.value for target in measurement.targets_copy()]
        observable = next(inst for inst in circuit if inst.name=='OBSERVABLE_INCLUDE')
        logical[basis] = np.zeros((1,len(sites)), np.uint8)
        logical[basis][0,[target.value for target in observable.targets_copy()]] = 1
        if basis=='x':
            data_sites = sites
        else:
            assert sites == data_sites
        layout = {}
        for inst in circuit:
            if inst.name == 'CX':
                targets = [target.value for target in inst.targets_copy()]
                for control, target in zip(targets[::2], targets[1::2], strict=True):
                    if (basis=='x' and target in sites) or (basis=='z' and control in sites):
                        check, site = (control,target) if basis=='x' else (target,control)
                        layout.setdefault(check, set()).add(sites.index(site))
        matrix = np.zeros((len(layout),len(sites)),np.uint8)
        for row, support in enumerate(layout.values()):
            matrix[row,list(support)] = 1
        checks[basis] = matrix
    assert len(checks['x'])+len(checks['z']) == len(data_sites)-1
    assert not np.any((checks['x'] @ checks['z'].T)%2)
    assert not np.any((checks['x'] @ logical['z'].T)%2) and not np.any((checks['z'] @ logical['x'].T)%2)
    assert (logical['x'] @ logical['z'].T).item()%2 == 1
    decoders = {basis:pymatching.Matching.from_check_matrix(checks[basis], faults_matrix=logical[basis]) for basis in checks}
    return len(data_sites), checks, logical, decoders


def residual(errors, checks, logical, decoders):
    wrong = np.zeros(len(errors),bool)
    for basis, bit in (('z',1),('x',2)):
        component = np.asarray((errors & bit) != 0,np.uint8)
        syndrome = (component @ checks[basis].T)%2
        observed = (component @ logical[basis].T)%2
        wrong |= (decoders[basis].decode_batch(syndrome) != observed)[:,0]
    return int(wrong.sum())


def spectrum(distance, maximum):
    sites, checks, logical, decoders = patch(distance)
    counts = []
    for weight in range(maximum+1):
        if weight == 0:
            counts.append(residual(np.zeros((1,sites),np.uint8),checks,logical,decoders))
            continue
        patterns = np.array(list(product((1,2,3),repeat=weight)),np.uint8)
        indices = np.array(list(combinations(range(sites),weight)))
        faults = 0
        chunk = max(1,4096//len(patterns))
        for start in range(0,len(indices),chunk):
            selected = indices[start:start+chunk]
            errors = np.zeros((len(selected),len(patterns),sites),np.uint8)
            for index in range(weight):
                errors[np.arange(len(selected))[:,None],np.arange(len(patterns)),selected[:,index,None]] = patterns[:,index]
            faults += residual(errors.reshape(-1,sites),checks,logical,decoders)
        assert 0 <= faults <= comb(sites,weight)*3**weight
        counts.append(faults)
    assert sum(counts[:(distance-1)//2+1])==0
    return counts


def run(scale):
    base = ROOT/'results/assessment'
    full = scale=='full'
    if full:
        assert json.loads((base/'smoke/storage_channel.json').read_bytes())['complete']
    models = []
    for distance in (3,5):
        sites = distance**2
        maximum = (sites if distance==3 else 4) if full else (3 if distance==3 else 2)
        counts = spectrum(distance,maximum)
        rates = []
        for physical in (.001,.003,.01):
            lower = sum(faults*(physical/3)**weight*(1-physical)**(sites-weight) for weight,faults in enumerate(counts))
            upper = lower + binom.sf(maximum,sites,physical)
            rates.append(dict(physical=physical,lower_round=lower,upper_round=upper))
        models.append(dict(distance=distance,counts=counts,rates=rates))
        print(scale,distance,counts,rates,flush=True)
    (base/scale/'storage_channel.json').write_text(json.dumps(dict(complete=True,models=models),indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=('smoke','full'))
    run(parser.parse_args().scale)
