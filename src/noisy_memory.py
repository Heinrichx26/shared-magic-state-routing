"""Decode both Pauli components of a stored logical qubit using an encoded Bell reference."""

from functools import lru_cache

import numpy as np
import pymatching
import stim


def measurement_product(letter, sites):
    return '*'.join(letter+str(site) for site in sites)


@lru_cache(maxsize=8)
def layers(distance, physical):
    settings=dict(distance=distance,rounds=1,after_clifford_depolarization=physical,
                  before_round_data_depolarization=physical,before_measure_flip_probability=physical,
                  after_reset_flip_probability=physical)
    templates=[stim.Circuit.generated('surface_code:rotated_memory_'+basis,**settings) for basis in ('x','z')]
    main=list(templates[1]); checks=next(inst for inst in main if inst.name=='MR')
    ancillas=[target.value for target in checks.targets_copy()]
    sites=[target.value for target in next(inst for inst in main if inst.name=='M').targets_copy()]
    support={site:[] for site in ancillas}; letters={}
    for inst in main:
        if inst.name=='CX':
            targets=[target.value for target in inst.targets_copy()]
            for control,target in zip(targets[::2],targets[1::2],strict=True):
                if control in support:
                    support[control].append(target); letters[control]='X'
                else:
                    support[target].append(control); letters[target]='Z'
    products=[measurement_product(letters[site],support[site]) for site in ancillas]
    reference=max([*ancillas,*sites])+1
    for basis,circuit in zip(('X','Z'),templates,strict=True):
        observable=next(inst for inst in circuit if inst.name=='OBSERVABLE_INCLUDE')
        products.append(measurement_product(basis,[reference,*[sites[target.value] for target in observable.targets_copy()]]))
    boundary=stim.Circuit('MPP '+' '.join(products))
    head=boundary.copy(); head.append('R',ancillas)
    if physical:
        head.append('X_ERROR',ancillas,physical)
    start=next(index for index,inst in enumerate(main) if inst.name=='TICK')
    end=next(index for index,inst in enumerate(main) if inst.name=='MR')+1
    bulk=stim.Circuit()
    for inst in main[start:end]:
        bulk.append(inst)
    if physical:
        bulk.append('X_ERROR',ancillas,physical)
    return head,bulk,boundary,len(ancillas)


def channel(distance, physical, rounds):
    head,bulk,boundary,count=layers(distance,physical)
    circuit=head.copy()
    for first,multiplicity in ((True,1),(False,rounds-1)):
        if not multiplicity:
            continue
        block=bulk.copy()
        for index in range(count):
            block.append('DETECTOR',[stim.target_rec(index-count),stim.target_rec(index-2*count-2*first)])
        circuit+=block*multiplicity
    circuit+=boundary
    for index in range(count):
        circuit.append('DETECTOR',[stim.target_rec(index-count-2),stim.target_rec(index-2*count-2)])
    for index in range(2):
        circuit.append('OBSERVABLE_INCLUDE',[stim.target_rec(index-2),stim.target_rec(index-(rounds+1)*count-4)],index)
    assert circuit.num_observables==2 and circuit.num_detectors==count*(rounds+1)
    return circuit


def failures(distance, physical, rounds, shots, seed):
    circuit=channel(distance,physical,rounds)
    decoder=pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    sampler=circuit.compile_detector_sampler(seed=seed)
    blocks=[]
    for offset in range(0,shots,512):
        syndrome,truth=sampler.sample(min(512,shots-offset),separate_observables=True)
        blocks.append(np.any(decoder.decode_batch(syndrome)!=truth,axis=1))
    return np.concatenate(blocks)
