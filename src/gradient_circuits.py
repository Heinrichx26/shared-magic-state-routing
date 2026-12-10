"""Parameter-shift circuits and an independent derivative of their observable."""

import hashlib
import json

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Statevector

from latency_paths import ROOT


def expectation(alpha, beta, gamma):
    return np.cos(alpha)*np.cos(gamma)-np.sin(alpha)*np.sin(beta)*np.sin(gamma)


def build():
    folder = ROOT/'data/gradient_inputs'; folder.mkdir(exist_ok=True)
    angle = np.pi/4; base = np.full(3,angle); rows=[]
    for direction in (1,-1):
        for target in range(3):
            tokens=[]
            for axis,(before,after) in enumerate([(['h'],['h']),([],[]),(['sdg','h'],['h','s'])]):
                tokens.extend(before); tokens.append('t')
                if axis==target:
                    tokens.append('s' if direction==1 else 'sdg')
                tokens.extend(after)
            circuit=QuantumCircuit(1,1)
            for gate in tokens:
                getattr(circuit,gate)(0)
            circuit.measure(0,0); name=('alpha','beta','gamma')[target]+('_plus' if direction==1 else '_minus')
            path=folder/(name+'.qasm'); path.write_text(qasm2.dumps(circuit)+'\n',encoding='utf-8')
            parsed=qasm2.load(str(path)); assert parsed.count_ops()['measure']==1 and parsed.count_ops()['t']==3
            measured=float(2*Statevector.from_instruction(parsed.remove_final_measurements(inplace=False)).probabilities()[0]-1)
            shifted=base.copy(); shifted[target]+=direction*np.pi/2
            assert abs(measured-expectation(*shifted))<1.e-12
            stops = [index for index,gate in enumerate(tokens) if gate=='t']
            gaps=[stops[0],stops[1]-stops[0]-1,stops[2]-stops[1]-1,len(tokens)-1-stops[2]]
            rows.append(dict(name=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),local_cliffords=gaps,z=measured))
    cosine,sine=np.cos(angle),np.sin(angle)
    derivative=np.array([-sine*cosine-cosine*sine*sine,-sine*cosine*sine,-cosine*sine-sine*sine*cosine])
    observable=np.array([row['z'] for row in rows]); assert np.allclose(derivative,(observable[:3]-observable[3:])/2,rtol=0,atol=1.e-12)
    return rows,derivative.tolist()
