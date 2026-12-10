from pathlib import Path
import csv
import hashlib
import json

import numpy as np


def verify_inputs(root):
    directory = root / 'data' / 'qasmbench'
    manifest = json.loads((directory / 'provenance.json').read_text(encoding='utf-8'))
    for entry in manifest['files']:
        assert hashlib.sha256((directory / entry['file']).read_bytes()).hexdigest() == entry['sha256']
    cultivation = root / 'data' / 'cultivation'
    record = json.loads((cultivation / 'zenodo_record.json').read_text(encoding='utf-8'))
    entry = next(item for item in record['files'] if item['key'] == 'stats.csv')
    assert 'md5:' + hashlib.md5((cultivation / 'stats.csv').read_bytes()).hexdigest() == entry['checksum']
    return dict(qasm_commit=manifest['commit'], verified_qasm_files=len(manifest['files']) - 1,
                verified_dataset_checksum=entry['checksum'])


def cultivation_curves(root):
    records = []
    with (root / 'data' / 'cultivation' / 'stats.csv').open(encoding='utf-8', newline='') as stream:
        for entry in csv.DictReader(stream, skipinitialspace=True):
            metadata = json.loads(entry['json_metadata'])
            if metadata['c'] != 'end2end-inplace-distillation':
                continue
            shots = int(entry['shots'])
            counts = json.loads(entry['custom_counts'])
            assert all(key[0] in 'CE' and key[1:].isdigit() for key in counts)
            assert shots == int(entry['discards']) + sum(counts.values())
            assert int(entry['errors']) == sum(value for key, value in counts.items() if key.startswith('E'))
            for threshold in (0, 20, 40, 60, 80):
                accepted = sum(value for key, value in counts.items() if int(key[1:]) >= threshold)
                errors = sum(value for key, value in counts.items() if key[0] == 'E' and int(key[1:]) >= threshold)
                if accepted:
                    records.append(dict(fault_distance=metadata['d1'], physical_error=metadata['p'],
                                        gap_bin_min=threshold, shots=shots, accepted=accepted, errors=errors,
                                        yield_per_attempt=accepted / shots, observed_error=errors / accepted,
                                        strong_id=entry['strong_id']))
    return records


def circuit_mix(records, names):
    traces = [records[name] for name in names]
    lengths = np.array([record['depth'] for record in traces], dtype=np.int64)
    layers = np.zeros((len(traces), max(lengths) + 1), dtype=np.int64)
    for index, trace in enumerate(traces):
        layers[index, :trace['depth']] = trace['layers']
    return layers, lengths


def mixtures(records):
    synthetic = ['adder5', 'conjunction8', 'phase12', 'ladder9'] * 2
    public = ['adder_n4', 'bigadder_n18', 'multiply_n13', 'multiplier_n15',
              'toffoli_n3', 'multiply_n13', 'bigadder_n18', 'multiplier_n15']
    for name in synthetic + public:
        assert records[name]['t_count'] > 0
    return {'generated': synthetic, 'public': public}
