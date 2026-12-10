"""Open-chain Ising kicks synthesized exactly over Clifford+T."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Statevector

from latency_paths import ROOT, cohort_dir


def chain_reference(width, depth):
    indices = np.arange(1 << width)
    signs = 1-2*((indices[:,None] >> np.arange(width)) & 1)
    phase = np.exp(-1j*np.pi/8*(signs[:,:-1]*signs[:,1:]).sum(axis=1))
    state = np.full(len(indices), 1/np.sqrt(len(indices)), dtype=complex)
    for _ in range(depth):
        state *= phase
        for site in range(width):
            state = np.cos(np.pi/8)*state-1j*np.sin(np.pi/8)*state[indices^(1<<site)]
    return state


def verify(source, width, depth):
    centre = width//2-1
    assert source.count_ops()['measure']==1 and source.data[-1].operation.name=='measure'
    assert source.find_bit(source.data[-1].qubits[0]).index==centre
    terminal = source.remove_final_measurements(inplace=False)
    state = Statevector.from_instruction(terminal).data
    reference = chain_reference(width,depth)
    indices=np.arange(len(state)); mask=(indices & (1<<centre))==0
    transformed=reference.copy()
    transformed[mask]=(reference[mask]+reference[indices[mask]^(1<<centre)])/np.sqrt(2)
    transformed[~mask]=(reference[indices[~mask]^(1<<centre)]-reference[~mask])/np.sqrt(2)
    fidelity = abs(np.vdot(transformed,state))**2
    observable=float(np.real(np.vdot(reference,reference[indices^(1<<centre)])))
    measured=float(2*np.sum(abs(state[mask])**2)-1)
    assert abs(fidelity-1)<1e-10 and abs(measured-observable)<1e-10
    return dict(width=width,depth=depth,centre=centre,expected_x=observable,circuit_x=measured,fidelity=float(fidelity))


def generate(width,depth):
    circuit = QuantumCircuit(width,1)
    for site in range(width):
        circuit.h(site)
    for _ in range(depth):
        for site in range(width-1):
            circuit.cx(site,site+1); circuit.t(site+1); circuit.cx(site,site+1)
        for site in range(width):
            circuit.h(site); circuit.t(site); circuit.h(site)
    centre=width//2-1; circuit.h(centre); circuit.measure(centre,0)
    folder=ROOT/'data/spin_inputs'; folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'ising_{width}_{depth}.qasm'; dest.write_text(qasm2.dumps(circuit)+'\n',encoding='utf-8')
    result=verify(qasm2.load(str(dest)),width,depth)
    result['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('scale',choices=('smoke','full')); scale=parser.parse_args().scale
    if scale=='full':
        assert (cohort_dir('smoke',spin=True)/'spin_checks.json').exists()
    folder=cohort_dir(scale,spin=True); folder.mkdir(parents=True,exist_ok=True)
    cases=[(4,2)] if scale=='smoke' else [(4,2),(4,8),(8,2),(8,8)]
    results=[generate(*case) for case in cases]
    (folder/'spin_checks.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8'); print(results)
