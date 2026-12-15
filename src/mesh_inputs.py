"""Extract diagonal phases and their valid intervals from public Fourier circuits."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from math import pi
import re
import subprocess
from urllib.request import urlopen

from network_inputs import rotation
from phase_network import DATA
from phase_service import OUT
from public_inputs import REVISION


WIDTHS = (18,29,63,160)


def source(width,download=False):
    name = f'qft_n{width}'
    folder = 'medium' if width==18 else 'large'
    entry = f'{folder}/{name}/{name}.qasm'
    url = f'https://raw.githubusercontent.com/pnnl/QASMBench/{REVISION}/{entry}'
    path = DATA/(name+'.qasm')
    if not path.exists() and download:
        try:
            with urlopen(url,timeout=20) as response:
                content = response.read()
        except OSError:
            content = subprocess.check_output(['gh','api',f'repos/pnnl/QASMBench/contents/{entry}?ref={REVISION}',
                                               '-H','Accept: application/vnd.github.raw+json'],timeout=70)
        assert content.startswith(b'OPENQASM 2.0;') and content.count(b'measure ')==width
        path.write_bytes(content)
    return path.read_bytes(),url


def extract(width,download=False):
    raw,url = source(width,download)
    labels = [1<<index for index in range(width)]
    seen = []
    measured = []
    terms = defaultdict(Fraction)
    count = 0
    for line in raw.decode('utf-8').splitlines():
        line = line.strip()
        wires = [int(index) for index in re.findall(r'q\[(\d+)\]',line)]
        if line.startswith('cx '):
            control,target = wires
            labels[target] ^= labels[control]
        elif line.startswith('u1('):
            value = line.split('(')[1].split(')')[0]
            if value in ('0','-0'):
                continue
            match = re.fullmatch(r'(-?)pi/(\d+)',value)
            assert match,value
            angle = Fraction(-1 if match[1] else 1,int(match[2]))
            indices = tuple(index for index in range(width) if labels[wires[0]]>>index&1)
            assert 1<=len(indices)<=2 and 0<len(seen)<width
            epochs = tuple(index<len(seen) for index in indices)
            terms[indices,epochs] += angle
            count += 1
        else:
            assert labels==[1<<index for index in range(width)]
            if line.startswith('h '):
                assert wires==[len(seen)] and not measured
                seen.extend(wires)
            elif line.startswith('measure '):
                measured.extend(wires)
            elif line.startswith('barrier'):
                assert len(seen)==width
            else:
                assert not line or line.startswith(('OPENQASM','include','qreg','creg','//')),line
    assert seen==measured==list(range(width))
    library = json.loads((DATA/'rotations.json').read_bytes())
    costs = {}
    def synthesis(angle):
        if angle in costs:
            return costs[angle]
        if angle>Fraction(1,4):
            remainder = angle-Fraction(1,2)
            assert remainder<0
            price,error = synthesis(remainder)
            result = price+1,error
        elif abs(float(angle)*pi)<1e-6:
            result = 0,abs(float(angle)*pi)
        else:
            assert abs(angle.numerator)==1 and angle.denominator>=4,angle
            name = ('-' if angle<0 else '')+'pi/'+str(angle.denominator)
            word,error = rotation(name,library,False)
            result = len(word),error
        costs[angle] = result
        return result
    work = []
    total_error = 0.
    skipped = 0
    for (indices,epochs),angle in sorted(terms.items()):
        assert angle
        cost,error = synthesis(angle)
        total_error += error
        if not cost:
            skipped += 1
            continue
        if len(indices)==2:
            first,last = indices
            assert epochs==(True,False) and angle==-Fraction(1,2**(last-first+1))
            work.append((first,last,cost+2))
        elif epochs[0]:
            work.append((indices[0],width,cost))
        else:
            work.append((-1,indices[0],cost))
    assert all(0<=first+1<=min(last,width-1) for first,last,cost in work)
    return work,dict(width=width,source=url,sha256=hashlib.sha256(raw).hexdigest(),phases=count,
                     distinct=len(terms),skipped=skipped,jobs=len(work),cost=sum(job[-1] for job in work),
                     max_error=max(value[1] for value in costs.values()),error_bound=total_error)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    parser.add_argument('--download',action='store_true')
    args = parser.parse_args()
    if args.mode=='full':
        assert json.loads((OUT/'mesh_inputs_smoke.json').read_bytes())['verified']
    records = []
    for width in WIDTHS if args.mode=='full' else (18,63):
        work,metadata = extract(width,args.download)
        assert metadata['max_error']<1.01e-6
        records.append(metadata)
        print(width,metadata['phases'],metadata['jobs'],metadata['error_bound'],flush=True)
    (OUT/f'mesh_inputs_{args.mode}.json').write_text(json.dumps(dict(verified=True,records=records),indent=1),encoding='utf8')
