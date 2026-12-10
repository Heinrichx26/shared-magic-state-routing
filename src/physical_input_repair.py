"""Losslessly inline the named adder gates and reindex its classical registers."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from qiskit import QuantumCircuit, qasm2

from phase_schedule import replay
from physical_study import DESIGN, ROOT, save_program, summarize


def signature(circuit):
    return [(instruction.operation.name,tuple(map(str,instruction.operation.params)),
             tuple(circuit.find_bit(bit).index for bit in instruction.qubits),
             tuple(circuit.find_bit(bit).index for bit in instruction.clbits)) for instruction in circuit.data]


def run(scale,checkout):
    import subprocess

    design=json.loads(DESIGN.read_bytes())
    assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==design['commit']
    sys.path[:0]=[str(checkout),str(checkout/'.external')]
    import main as upstream

    name='arithmetic/ftcb-adder-10q'
    source=checkout/'benchmarks'/(name+'.qasm')
    original=qasm2.load(str(source)).decompose(gates_to_decompose=['majority','unmaj'])
    normalized=QuantumCircuit(original.num_qubits,original.num_clbits)
    for instruction in original.data:
        normalized.append(instruction.operation,[original.find_bit(bit).index for bit in instruction.qubits],
                          [original.find_bit(bit).index for bit in instruction.clbits])
    directory=ROOT/'data/physical_inputs'
    directory.mkdir(exist_ok=True,parents=True)
    dest=directory/'ftcb-adder-10q-normalized.qasm'
    dest.write_text(qasm2.dumps(normalized)+'\n',encoding='utf-8')
    assert signature(original)==signature(qasm2.load(str(dest)))
    assert original.count_ops()['measure']==5
    from shutil import copyfile
    copyfile(checkout/'LICENSE',directory/'MiniFlash-LICENSE.txt')
    rows=[]
    out=ROOT/'results/assessment'/scale
    if scale=='full':
        assert json.loads((out.parent/'smoke/physical_input_repair.json').read_bytes())['complete']
    for factories,mode in (design['resources'][:1] if scale=='smoke' else design['resources']):
        base=upstream.compile(dest,cache_dir=out/'template_cache',factories=factories,factory_mode=mode)
        record=dict(circuit=name,family='arithmetic',factories=factories,mode=mode,status='ok',smoke_input=False,
                    author=summarize(base),policies={})
        for policy in ['author',*design['policies']]:
            changed=replay(base,policy)
            values=summarize(changed)
            if policy=='author':
                assert values==record['author']
            else:
                record['policies'][policy]=values
            save_program(out/'physical_plans'/('normalized_adder_'+mode+'_'+policy+'.json.gz'),changed)
        rows.append(record)
    result=dict(complete=True,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                normalized_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),expanded_gate_count=len(original.data),
                verified_terminal_measurements=5,rows=rows)
    (out/'physical_input_repair.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')
    print(scale,[(row['mode'],row['author']['runtime_steps'],row['policies']['rank_queue']['runtime_steps']) for row in rows])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    parser.add_argument('checkout',type=Path)
    options=parser.parse_args()
    run(options.scale,options.checkout.resolve())
