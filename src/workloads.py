from collections import Counter
from pathlib import Path
import json

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import CDKMRippleCarryAdder
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import RemoveBarriers


def circuit_families():
    adder = CDKMRippleCarryAdder(5, kind='fixed')
    tree = QuantumCircuit(15)
    pairs = [(0, 1, 8), (2, 3, 9), (4, 5, 10), (6, 7, 11), (8, 9, 12), (10, 11, 13), (12, 13, 14)]
    for left, right, destination in pairs:
        tree.ccx(left, right, destination)
    tree.t(14)
    for left, right, destination in reversed(pairs):
        tree.ccx(left, right, destination)
    phases = QuantumCircuit(12)
    for offset in range(4):
        for index in range(0, 12, 3):
            first, second, third = [(index + offset + shift) % 12 for shift in range(3)]
            phases.h(third)
            phases.ccx(first, second, third)
            phases.h(third)
    serial = QuantumCircuit(9)
    for repeat in range(3):
        for index in range(7):
            serial.ccx(index, index + 1, index + 2)
    return dict(adder5=adder, conjunction8=tree, phase12=phases, ladder9=serial)


def extract_layers(circuit):
    basis = ['x', 'z', 'h', 's', 'sdg', 't', 'tdg', 'cx']
    native = transpile(circuit, basis_gates=basis, optimization_level=0, seed_transpiler=2041)
    ends = [0] * native.num_qubits
    demands = []
    for operation in native.data:
        qubits = [native.find_bit(qubit).index for qubit in operation.qubits]
        layer = max(ends[index] for index in qubits)
        for index in qubits:
            ends[index] = layer + 1
        while layer >= len(demands):
            demands.append(0)
        if operation.operation.name in ('t', 'tdg'):
            demands[layer] += 1
    counts = dict(Counter(operation.operation.name for operation in native.data))
    assert sum(demands) == counts.get('t', 0) + counts.get('tdg', 0)
    assert len(demands) == native.depth()
    return dict(qubits=native.num_qubits, depth=len(demands), t_count=sum(demands), gate_counts=counts, layers=demands)


def generate_workloads(path):
    records = {name: extract_layers(circuit) for name, circuit in circuit_families().items()}
    for record in records.values():
        record['source'] = 'generated'
    for source in sorted((Path(path).parent / 'qasmbench').glob('*.qasm')):
        circuit = qasm2.load(str(source), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        circuit = circuit.remove_final_measurements(inplace=False)
        circuit = PassManager(RemoveBarriers()).run(circuit)
        record = extract_layers(circuit)
        record['source'] = 'QASMBench'
        records[source.stem] = record
    Path(path).write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    return records
