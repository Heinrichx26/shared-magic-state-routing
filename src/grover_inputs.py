"""Generate search circuits and verify their ideal marked-output probabilities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Statevector
from latency_paths import cohort_dir


ROOT = Path(__file__).resolve().parents[1]


def mark_ones(circuit, width):
    controls = list(range(width-1)); target = width-1
    chain = [(controls[0],controls[1],width)] if width>3 else []
    chain.extend((width+index-2,controls[index],width+index-1) for index in range(2,width-2))
    circuit.h(target)
    for gate in chain:
        circuit.ccx(*gate)
    circuit.ccx(chain[-1][2] if chain else controls[0],controls[-1],target)
    for gate in reversed(chain):
        circuit.ccx(*gate)
    circuit.h(target)


def verify(source, width, reference):
    assert source.count_ops().get('measure',0)==width
    for index,inst in enumerate(source.data[-width:]):
        assert inst.operation.name=='measure' and source.find_bit(inst.qubits[0]).index==source.find_bit(inst.clbits[0]).index==index
    state=Statevector.from_instruction(source.remove_final_measurements(inplace=False))
    probs=state.probabilities(); size=1<<width
    assert abs(probs[size-1]-reference)<1e-10 and probs[size:].sum()<1e-12
    assert np.max(np.abs(probs[:size-1]-(1-reference)/(size-1)))<1e-10
    return float(probs[size-1])


def generate(width):
    size=1<<width; theta=np.arcsin(size**-.5); repeats=int(np.floor(np.pi/(4*theta)))
    reference=float(np.sin((2*repeats+1)*theta)**2)
    circuit=QuantumCircuit(2*width-3,width); data=list(range(width)); circuit.h(data)
    for _ in range(repeats):
        mark_ones(circuit,width)
        circuit.h(data);circuit.x(data);mark_ones(circuit,width);circuit.x(data);circuit.h(data)
    circuit.measure(data,data)
    folder=ROOT/'data/search_inputs';folder.mkdir(parents=True,exist_ok=True)
    file=folder/f'grover{width}.qasm';file.write_text(qasm2.dumps(circuit)+'\n',encoding='utf-8')
    checked=verify(qasm2.load(str(file)),width,reference)
    return dict(width=width,ancillas=width-3,iterations=repeats,space=size,mark=size-1,probability=reference,
                statevector_probability=checked,sha256=hashlib.sha256(file.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('scale',choices=('smoke','full')); scale=parser.parse_args().scale
    folder=cohort_dir(scale,search=True); folder.mkdir(parents=True,exist_ok=True)
    if scale=='full':
        assert (cohort_dir('smoke',search=True)/'search_checks.json').is_file()
    records=[generate(width) for width in ([3] if scale=='smoke' else [3,4,5,6])]
    (folder/'search_checks.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8'); print(records)
