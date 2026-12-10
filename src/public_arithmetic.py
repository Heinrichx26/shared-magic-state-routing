"""Run the author's PureMagic transpiler and scheduler on all five local QASMBench inputs."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qiskit import QuantumCircuit, qasm2, transpile

from physical_input_repair import signature
from puremagic_study import COMMIT, ROOT, invoke, trial


def prepare(source, folder, author_transpiler):
    basis = ['h', 'x', 'z', 's', 'sdg', 't', 'tdg', 'cx']
    original = qasm2.load(str(source), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    compiled = transpile(original, basis_gates=basis, optimization_level=0, seed_transpiler=2041)
    flat = QuantumCircuit(compiled.num_qubits, compiled.num_clbits)
    for entry in compiled.data:
        assert entry.operation.name in basis + ['barrier', 'measure']
        flat.append(entry.operation, [compiled.find_bit(qubit).index for qubit in entry.qubits],
                    [compiled.find_bit(bit).index for bit in entry.clbits])
    canonical = folder/(source.stem+'.cliffordt.qasm')
    canonical.write_text(qasm2.dumps(flat)+'\n', encoding='utf-8')
    assert signature(qasm2.load(str(canonical))) == signature(compiled)
    target = folder/(source.stem+'.trans')
    invoke(author_transpiler, folder, ['-i', canonical.name, '-o', target.name, '-m', '1'], False)
    counts = compiled.count_ops()
    paulis = target.read_text(encoding='utf-8').splitlines()
    native_t = sum('<T>' in line for line in paulis)
    native_m = sum('<M>' in line for line in paulis)
    measured = {flat.find_bit(entry.qubits[0]).index for entry in flat.data if entry.operation.name == 'measure'}
    appended = flat.num_qubits - len(measured)
    assert native_t == counts.get('t', 0) + counts.get('tdg', 0) and native_m == counts.get('measure', 0) + appended
    return dict(circuit=source.stem, qubits=flat.num_qubits, t_count=native_t, measurements=native_m,
                input_measurements=counts.get('measure', 0), author_appended_readouts=appended,
                qasm_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                canonical_sha256=hashlib.sha256(canonical.read_bytes()).hexdigest(),
                trans_sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def run(options):
    scale = options.scale
    checkout = options.checkout.resolve()
    assert subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip() == COMMIT
    directory = ROOT/'results/assessment'/scale
    if scale == 'full':
        assert json.loads((directory.parent/'smoke/public_arithmetic.json').read_bytes())['complete']
    trace_dir = directory/'arithmetic_traces'
    trace_dir.mkdir(parents=True, exist_ok=True)
    input_dir = ROOT/'data/compiled_arithmetic'
    input_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted((ROOT/'data/qasmbench').glob('*.qasm'))
    if scale == 'smoke':
        sources = [source for source in sources if source.stem == 'adder_n4']
    inputs = [prepare(source, input_dir, options.transpiler) for source in sources]
    seeds = [17, 23, 53, 71, 83, 97] if scale == 'full' else [17]
    with tempfile.TemporaryDirectory(prefix='qst-native-arithmetic-', ignore_cleanup_errors=True) as base:
        def execute(arguments):
            record, mode, seed = arguments
            name = record['circuit']
            return trial(checkout, options.instrumented, options.native, Path(base), name, mode, seed,
                         trace_dir, seed == 17, input_dir/(name+'.trans'))

        jobs = [(record, mode, seed) for record in inputs for mode in ('bus', 'shared') for seed in seeds]
        with ThreadPoolExecutor(max_workers=2) as executor:
            rows = list(executor.map(execute, jobs))
    result = dict(complete=True, commit=COMMIT, maximum_transpile_weight=1, inputs=inputs, rows=rows)
    (directory/'public_arithmetic.json').write_text(json.dumps(result, indent=1)+'\n', encoding='utf-8')
    print(scale, len(rows), 'checked schedules', sum(record['cycles'] for record in rows), 'logical cycles')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    parser.add_argument('checkout', type=Path)
    for program in ('transpiler', 'instrumented', 'native'):
        parser.add_argument(program)
    run(parser.parse_args())
