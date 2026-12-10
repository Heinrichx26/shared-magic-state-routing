"""Replay the published detector sampler for a specified surface-code cultivation stage."""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sinter
import stim

from trace_ports import ROOT, outcomes
from telemetry_study import costs_for, instance


COMMIT = 'ec28f6b95d7e7dad30f01e2ac8f37e9ed6c69dbc'
PREFIX = '2025/HCultivationSurfaceCode/'


def read_blob(checkout, name):
    return subprocess.check_output(['git', '-C', str(checkout), 'show', f'{COMMIT}:{PREFIX}{name}'])


@dataclass
class Stage:
    noise: float
    repetitions: int
    seed: int
    shots: int
    accepted: int
    errors: int
    author_shots: int
    author_accepted: int
    circuit_path: str
    circuit_sha256: str
    author_strong_id: str


def replay(checkout, upstream, reference, noise, repetitions, count, seed):
    filename = (f'circuits/HCultivationSurfaceCode/c=init-H,d1=3,p={noise},'
                f'num_ghz_measurements={repetitions},noise=uniform.stim')
    raw = read_blob(checkout, filename)
    circuit = stim.Circuit(raw.decode())
    runner = upstream.PostSelectionSampler().compiled_sampler_for_task(sinter.Task(circuit=circuit))
    runner.stim_sampler = circuit.compile_detector_sampler(seed=seed)
    observation = circuit.compile_detector_sampler(seed=seed)
    acceptance = []
    errors = 0
    accepted = 0
    for begin in range(0, count, 2048):
        size = min(2048, count-begin)
        record = runner.sample(size)
        accepted += record.shots-record.discards
        errors += record.errors
        events, _ = observation.sample(shots=size, separate_observables=True)
        hits = ~events[:, runner.post_selected_detectors == 1].any(axis=1)
        assert hits.sum() == record.shots-record.discards
        acceptance.append(hits)
    reference_shots = int(reference['shots'])
    result = Stage(noise, repetitions, seed, count, accepted, errors, reference_shots,
                   reference_shots-int(reference['discards']), filename, hashlib.sha256(raw).hexdigest(),
                   reference['strong_id'])
    return asdict(result), np.concatenate(acceptance)


def run(checkout, scale):
    assert subprocess.check_output(['git','-C', str(checkout),'rev-parse','HEAD'], text=True).strip()==COMMIT
    out=ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((out.parent/'smoke/protocol_yields.json').read_bytes())['complete']
    folder=out/'protocol_acceptance'
    folder.mkdir(exist_ok=True, parents=True)
    sampler=read_blob(checkout, 'sampler/sinter_sampler.py')
    published=read_blob(checkout, 'stats_combined.csv')
    lookup={}
    for row in csv.DictReader(io.StringIO(published.decode('utf-8-sig')), skipinitialspace=True):
        parameters=json.loads(row['json_metadata'])
        if (row['decoder']=='PostSelectionSampler' and parameters.get('c')=='init-H'
                and parameters.get('d1')==3 and parameters.get('noise')=='uniform'):
            key=(parameters['p'],parameters['num_ghz_measurements'])
            assert key not in lookup
            lookup[key]=row
    chosen=sorted(lookup) if scale=='full' else [(0.001,1)]
    count=32768 if scale=='full' else 2048
    rows,streams=[],{}
    with tempfile.TemporaryDirectory() as temporary:
        library=Path(temporary)/'upstream_sampler.py'
        library.write_bytes(sampler)
        spec=importlib.util.spec_from_file_location('upstream_sampler', library)
        upstream=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        for index,(noise,repetitions) in enumerate(chosen):
            record,bits=replay(checkout, upstream, lookup[(noise,repetitions)], noise,repetitions,count,104501+index)
            record['bitstream']=f'protocol_acceptance/stage_{index}.bits.gz'
            (out/record['bitstream']).write_bytes(gzip.compress(np.packbits(bits).tobytes(),mtime=0))
            rows.append(record)
            streams[(noise,repetitions)]=bits
    batches=[]
    geometry, bank_size, _=instance('split')
    cost, patterns=costs_for(geometry,bank_size)
    groups=[[(.0005,1),(.0005,2),(.001,1),(.001,2)],[(.001,2),(.001,3),(.002,2),(.002,3)]]
    if scale=='smoke':
        groups=[[(.001,1)]*4]
    for group in groups:
        columns=np.stack([streams[key] for key in group], axis=1)
        if scale=='smoke':
            columns=streams[group[0]].reshape(-1,4)
        powers=np.array([8,4,2,1])
        for order in ((0,1,2,3),(0,2,1,3),(0,3,1,2)):
            states=columns[:,order]@powers
            histogram=np.bincount(states,minlength=16)
            ranks=cost[-1].ravel()[(patterns[:,np.argsort(order)] @ powers)]
            batches.append(dict(settings=group, bank_order=order, joint_histogram=histogram.tolist(),
                                ranks=ranks.tolist(), limits=outcomes(ranks,histogram)))
    result=dict(complete=True,commit=COMMIT,scope='distance-three init-H stage, uniform noise, PostSelectionSampler',
                sampler_sha256=hashlib.sha256(sampler).hexdigest(), counts_sha256=hashlib.sha256(published).hexdigest(),
                rows=rows, independently_sampled_four_output_batches=batches)
    (out/'protocol_yields.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print(scale,len(rows),'settings',count*len(rows),'shots; max absolute yield difference',
          max(abs(row['accepted']/row['shots']-row['author_accepted']/row['author_shots']) for row in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke','full'])
    parser.add_argument('checkout', type=Path)
    options=parser.parse_args()
    run(options.checkout.resolve(), options.scale)
