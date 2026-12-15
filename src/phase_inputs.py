"""Public circuit clocks and exact phase expansions of Boolean cost functions."""

import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

from phase_network import DATA,PUBLIC,qasm_blocks
from phase_pipeline import circuit_clock


SATLIB = 'https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/'
DIGESTS = {'uf20-91':'be2835295e8500bb28f0314eba70bd0deaff1250b187260f7b6d0772bdf111a5',
           'uf50-218':'a40862e52dfdce78620b037254579a02dbda8182d2879433658a4c15cb00327c'}
BOOLEAN = ('sat_n11','multiply_n13','multiplier_n15','adder_n28')
COSTS = DATA/'satlib_costs.json'


def signs(literals):
    terms = []
    for degree in range(1,len(literals)+1):
        for subset in combinations(range(len(literals)),degree):
            sign = (-1)**(1+sum(literals[index]<0 for index in subset))
            terms.append((sum(1<<index for index in subset),sign*(1<<(3-len(literals)))))
    values = [sum(weight*((mask & state).bit_count()%2) for mask,weight in terms) for state in range(1<<len(literals))]
    target = [4*int(all(((state>>index)&1)==(literal<0) for index,literal in enumerate(literals))) for state in range(len(values))]
    assert all((value-ideal+target[0])%8==0 for value,ideal in zip(values,target))
    return [(sum(1<<(abs(literal)-1) for index,literal in enumerate(literals) if mask>>index&1),weight) for mask,weight in terms]


def import_costs():
    collection = {}
    for series,digest in DIGESTS.items():
        with urlopen(SATLIB+series+'.tar.gz',timeout=30) as response:
            content = response.read()
        assert hashlib.sha256(content).hexdigest()==digest
        width,clauses = map(int,series[2:].split('-'))
        with tarfile.open(fileobj=io.BytesIO(content)) as archive:
            for serial in range(1,10):
                filename = f'uf{width}-0{serial}.cnf'
                member = next(item for item in archive.getmembers() if Path(item.name).name==filename)
                raw = archive.extractfile(member).read()
                lines = raw.decode('ascii').splitlines()
                header = next(index for index,line in enumerate(lines) if line.startswith('p cnf'))
                assert list(map(int,lines[header].split()[2:]))==[width,clauses]
                weights = {}
                for line in lines[header+1:header+1+clauses]:
                    first,second,third,end = map(int,line.split())
                    literals = (first,second,third)
                    assert end==0 and len(set(map(abs,literals)))==3 and all(1<=abs(literal)<=width for literal in literals)
                    for mask,weight in signs(literals):
                        weights[mask] = (weights.get(mask,0)+weight)%8
                terms = [(mask,value) for mask,value in weights.items() if value]
                collection[filename[:-4]] = dict(width=width,clauses=clauses,source=SATLIB+series+'.tar.gz',
                                                member=member.name,sha256=hashlib.sha256(raw).hexdigest(),terms=terms)
                print(filename,clauses,len(terms))
    COSTS.write_text(json.dumps(collection,separators=(',',':')),encoding='utf8')


def widths():
    result = {name:int(name.split('_n')[1]) for name in PUBLIC+BOOLEAN}
    result.update({name:row['width'] for name,row in json.loads(COSTS.read_bytes()).items()})
    return result


def boolean_clock(name,local,touched=None):
    path = next((folder/(name+'.qasm') for folder in (DATA,DATA.parent/'large',DATA.parent/'qasmbench') if (folder/(name+'.qasm')).exists()))
    widths_by_register = {}
    width = sum(mask.bit_count() for mask in local)
    owner = [next(node for node,mask in enumerate(local) if (mask>>wire)&1) for wire in range(width)]
    gaps,blocks,words = [],[],[]
    gap = count = measured = 0
    changed = 0
    for source in path.read_text(encoding='utf8').splitlines():
        line = source.partition('//')[0].strip()
        if not line or line.startswith(('include','OPENQASM','creg','barrier')):
            continue
        if line.startswith('qreg'):
            register,extent = re.fullmatch(r'qreg (\w+)\[(\d+)\];',line).groups()
            widths_by_register[register] = count
            count += int(extent)
            continue
        gate = line.split()[0]
        wires = [widths_by_register[reg]+int(index) for reg,index in re.findall(r'(\w+)\[(\d+)\]',line.partition('->')[0])]
        assert len(wires)==len(set(wires)) and all(0<=wire<width for wire in wires)
        if gate in ('h','x','measure'):
            assert len(wires)==1
            measured += int(gate=='measure')
            gap += 1
            changed |= 1<<wires[0]
            continue
        assert gate in ('cx','ccx') and len(wires)==(2 if gate=='cx' else 3)
        if gate=='cx' and owner[wires[0]]==owner[wires[1]]:
            gap += 1
            changed |= 1<<wires[1]
            continue
        if touched is not None:
            touched.append(changed | (1<<wires[-1]))
        changed = 1<<wires[-1]
        terms = signs([-(wire+1) for wire in wires])
        gaps.append(gap+1)
        blocks.append([mask for mask,value in terms])
        words.append([1]*len(terms))
        gap = 1
    assert count==width and measured and blocks
    return blocks,words,gaps+[gap]


def problem(name,local):
    if name in PUBLIC:
        gaps,words,gates = circuit_clock(name,local)
        return qasm_blocks(name),words,gaps
    if name in BOOLEAN:
        return boolean_clock(name,local)
    sample = json.loads(COSTS.read_bytes())[name]
    columns,weights = zip(*sample['terms'])
    assert sum(mask.bit_count() for mask in local)==sample['width']
    lengths = [2 if value in (3,5) else 1 for value in weights]
    width = max(mask.bit_count() for mask in local)
    return [list(columns)],[lengths],[width,4*width]


if __name__=='__main__':
    import_costs()
