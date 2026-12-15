"""Compile and verify nonarithmetic QASMBench inputs for routed replay."""

import argparse
import json
import re
from hashlib import sha256

import numpy as np

from public_inputs import ROOT, REVISION, TOFFOLI, check_matrix


DIRECTORY = ROOT/'data'/'network'
NAMES = ('sat_n11','ising_n26','qft_n18','ising_n34','qft_n29')


def rotation(angle, library, generate):
    import mpmath as precision
    precision.mp.dps = 50
    if 'pi' in angle:
        assert re.fullmatch(r'-?pi/\d+',angle)
        theta = (-1 if angle.startswith('-') else 1)*precision.pi/int(angle.split('/')[1])
    else:
        theta = precision.mpf(angle)
    if angle in ('pi/4','-pi/4'):
        library[angle] = 't' if angle=='pi/4' else 'd'
    if angle not in library:
        assert generate
        from pygridsynth import gridsynth_gates
        word = gridsynth_gates(theta,precision.mpf('0.000001'))
        assert set(word)<=set('HTSWXYZI')
        library[angle] = ''.join(symbol.lower() for symbol in reversed(word) if symbol not in 'WI')
    word = library[angle]
    gates = {'h':np.array([[1,1],[1,-1]])/np.sqrt(2),'t':np.diag([1,np.exp(1j*np.pi/4)]),
             's':np.diag([1,1j]),'x':np.array([[0,1],[1,0]]),'z':np.diag([1,-1]),'y':np.array([[0,-1j],[1j,0]])}
    gates['d'] = gates['t'].conj().T
    target = np.diag([1,np.exp(1j*float(theta))])
    realized = np.eye(2,dtype=complex)
    for symbol in word:
        realized = gates[symbol]@realized
    overlap = np.trace(target.conj().T@realized)
    error = float(np.linalg.norm(realized-target*(overlap/abs(overlap)),ord=2))
    assert error<1.01e-6,(angle,word,error)
    return word,error


def parse(text, library, generate):
    widths = {}
    count = 0
    operations = []
    errors = []
    words = {}
    for row in text.splitlines():
        line = row.partition('//')[0].strip()
        if not line or line.startswith(('include','OPENQASM','creg')):
            continue
        if line.startswith('qreg'):
            name,width = re.findall(r'qreg (\w+)\[(\d+)\]',line)[0]
            widths[name] = count,int(width)
            count += int(width)
            continue
        label,_,argument = line.partition(' ')
        wires = []
        for name,index in re.findall(r'(\w+)\[(\d+)\]',argument.split('->')[0]):
            start,size = widths[name]
            assert 0<=int(index)<size
            wires.append(start+int(index))
        if label=='barrier' and not wires:
            assert len(widths)==1
            wires = list(range(count))
        assert wires
        if label.startswith(('u1(','rz(')):
            angle = label.partition('(')[2].rstrip(')')
            if angle not in words:
                words[angle] = rotation(angle,library,generate)
            word,error = words[angle]
            errors.append(error)
            operations.extend(('tdg' if symbol=='d' else symbol,tuple(wires)) for symbol in word)
        elif label=='ccx':
            operations.extend((gate,tuple(wires[index] for index in indices)) for gate,*indices in TOFFOLI)
        else:
            assert label in ('h','x','cx','barrier','measure') and (label=='barrier' or len(wires)==1+(label=='cx'))
            operations.append((label,tuple(wires)))
    return count,operations,errors


def circuit(name):
    if name not in NAMES:
        from frontier import circuit as arithmetic
        return arithmetic(name)[:2]
    text = (DIRECTORY/(name+'.qasm')).read_text(encoding='utf-8')
    width,stream,_ = parse(text,json.loads((DIRECTORY/'rotations.json').read_bytes()),False)
    previous = [set() for wire in range(width)]
    targets = []
    masks = []
    degrees = []
    operations = []
    for kind,wires in stream:
        parents = set().union(*(previous[wire] for wire in wires))
        if kind=='barrier':
            for wire in wires:
                previous[wire] = parents
            continue
        node = len(masks)
        for parent in sorted(parents):
            targets[parent].append(node)
        for wire in wires:
            previous[wire] = {node}
        degrees.append(len(parents))
        operations.append(wires)
        masks.append(-int(kind in ('t','tdg')))
        targets.append([])
    graph = (np.array(masks,np.int64),np.array(degrees,np.int32),
             np.cumsum([0]+list(map(len,targets)),dtype=np.int32),
             np.array([child for group in targets for child in group],np.int32),width)
    return graph,operations


def prepare(mode, download):
    if mode=='full':
        assert json.loads((ROOT/'results/network_inputs_smoke.json').read_bytes())['verified']
    check_matrix()
    destination = DIRECTORY/'rotations.json'
    library = json.loads(destination.read_bytes()) if destination.exists() else {}
    reports = []
    names = NAMES if mode=='full' else NAMES[:3]
    for name in names:
        group = 'large' if name in NAMES[3:] else 'medium'
        url = f'https://raw.githubusercontent.com/pnnl/QASMBench/{REVISION}/{group}/{name}/{name}.qasm'
        source = DIRECTORY/(name+'.qasm')
        if download and not source.exists():
            import requests
            DIRECTORY.mkdir(exist_ok=True)
            response = requests.get(url,timeout=20)
            response.raise_for_status()
            source.write_bytes(response.content)
        raw = source.read_bytes()
        width,operations,errors = parse(raw.decode('utf8'),library,download)
        assert width==int(name.split('_n')[1])
        counts = dict(name=name,width=width,source=url,digest=sha256(raw).hexdigest(),rotations=len(errors),
                      error_sum=round(sum(errors),10),max_error=round(max(errors,default=0.),10),
                      injections=sum(gate in ('t','tdg') for gate,wires in operations),
                      controlled=sum(gate=='cx' for gate,wires in operations))
        assert counts['injections'] and counts['controlled'] and counts['error_sum']<.002
        reports.append(counts)
        print(name,counts['injections'],counts['controlled'],counts['error_sum'],flush=True)
    if download:
        destination.write_text(json.dumps(library,indent=1,sort_keys=True),encoding='utf-8')
    return dict(verified=True,records=reports)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    parser.add_argument('--download',action='store_true')
    arguments = parser.parse_args()
    output = prepare(arguments.mode,arguments.download)
    (ROOT/f'results/network_inputs_{arguments.mode}.json').write_text(json.dumps(output,indent=1),encoding='utf-8')
