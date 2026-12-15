"""Pin larger QASMBench inputs and expand each Toffoli exactly."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/large'
REVISION = '357b942396d5c2b7cbc1c229c585a6ef5ccaebac'
NAMES = ('adder_n28', 'adder_n64', 'adder_n118', 'adder_n433', 'multiplier_n45', 'multiplier_n75')
TOFFOLI = (('h', 2), ('cx', 1, 2), ('tdg', 2), ('cx', 0, 2), ('t', 2), ('cx', 1, 2),
           ('tdg', 2), ('cx', 0, 2), ('t', 1), ('t', 2), ('h', 2), ('cx', 0, 1),
           ('t', 0), ('tdg', 1), ('cx', 0, 1))


def check_matrix():
    actual = np.eye(8, dtype=complex)
    ideal = actual.copy()
    ideal[[3, 7]] = ideal[[7, 3]]
    for name, *wires in TOFFOLI:
        bit = 1 << wires[0]
        for index in range(8):
            if name == 'cx':
                target = 1 << wires[1]
                if index & bit and not index & target:
                    actual[[index, index+target]] = actual[[index+target, index]]
            elif name == 'h':
                if not index & bit:
                    actual[[index, index+bit]] = np.array([[1, 1], [1, -1]]) @ actual[[index, index+bit]] / np.sqrt(2)
            elif index & bit:
                actual[index] *= np.exp((1 if name == 't' else -1)*1j*np.pi/4)
    error = float(np.abs(actual-ideal).max())
    assert error < 1e-12
    return error


def expand(original, name):
    lines = [row.strip() for row in original.decode('utf8').splitlines() if row.strip()]
    width = int(name.split('_n')[1])
    assert re.fullmatch(r'qreg q0?\['+str(width)+r'\];', lines[2])
    output = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{width}];', f'creg c[{width}];']
    totals = Counter()
    for line in lines[3:]:
        operation = line.split()[0]
        if operation == 'creg':
            continue
        totals[operation] += 1
        wires = [int(token) for token in re.findall(r'q0?\[(\d+)\]', line)]
        assert all(0 <= wire < width for wire in wires)
        if operation == 'barrier':
            assert wires or line in ('barrier q;', 'barrier q0;')
            wires = wires or list(range(width))
        if operation == 'measure':
            assert len(wires) == 1
            bit = int(re.search(r'\[(\d+)\];$', line)[1])
            output.append(f'measure q[{wires[0]}] -> c[{bit}];')
            continue
        assert operation in ('ccx', 'cx', 'x', 'barrier')
        for gate, *indices in (TOFFOLI if operation == 'ccx' else [(operation, *range(len(wires)))]):
            output.append(gate + ' ' + ','.join(f'q[{wires[index]}]' for index in indices)+';')
    assert totals['measure'] and totals['ccx'] and totals['cx']
    return ('\n'.join(output)+'\n').encode('ascii'), dict(totals)


def prepare(full, download=False):
    records = []
    error = check_matrix()
    if download:
        DATA.mkdir(exist_ok=True)
    for name in (NAMES if full else NAMES[::4]):
        path = DATA / (name+'.qasm')
        url = f'https://raw.githubusercontent.com/pnnl/QASMBench/{REVISION}/large/{name}/{name}.qasm'
        if download and not path.exists():
            import requests
            response = requests.get(url, timeout=25)
            response.raise_for_status()
            raw = response.content
        else:
            raw = path.read_bytes()
        expanded, counts = expand(raw, name)
        if download:
            path.write_bytes(raw)
            (DATA / (name+'.cliffordt.qasm')).write_bytes(expanded)
        assert expanded == (DATA / (name+'.cliffordt.qasm')).read_bytes()
        print(name, 'T', 7*counts['ccx'], 'controlled flips', counts['cx']+6*counts['ccx'])
        records.append(dict(name=name, url=url, original=sha256(raw).hexdigest(), expanded=sha256(expanded).hexdigest(), counts=counts))
    return dict(verified=True, revision=REVISION, error=error, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.mode == 'full':
        assert json.loads((ROOT/'results/public_inputs_smoke.json').read_bytes())['verified']
    result = prepare(args.mode == 'full', args.download)
    (ROOT/f'results/public_inputs_{args.mode}.json').write_text(json.dumps(result, indent=1), encoding='utf8')
