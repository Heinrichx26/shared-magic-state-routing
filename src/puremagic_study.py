"""Read native PureMagic ready bits before route selection and certify empirical one-port coverage."""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from bank_transport import transport


ROOT = Path(__file__).resolve().parents[1]
COMMIT = '8cd7ecca0850f0714932963af1ed4ef760a0fea6'


def invoke(binary, directory, options, observe):
    if os.name == 'nt':
        location = '/mnt/' + directory.drive[0].lower() + '/' + directory.as_posix()[3:]
        command = ['wsl','-d','Ubuntu','--cd',location,'--','env','RAYON_NUM_THREADS=2']
        if observe:
            command.append('QST_READY_LOG=1')
        command += [binary,*options]
    else:
        command = [binary,*options]
    environment = {**os.environ,'RAYON_NUM_THREADS':'2'}
    if observe:
        environment['QST_READY_LOG'] = '1'
    process = subprocess.run(command,cwd=directory,capture_output=True,timeout=100,env=environment,check=True)
    return process.stdout.decode('utf-8',errors='replace')


def trace_rates(bitstrings):
    count = len(bitstrings)
    marginal = max(int(sum(bits[index]=='1' for bits in bitstrings)) for index in range(4))
    left = np.bincount([int(bits[:2],2) for bits in bitstrings],minlength=4).astype(np.int64)
    right = np.bincount([int(bits[2:],2) for bits in bitstrings],minlength=4).astype(np.int64)
    cost = np.ones((4,4),dtype=np.int64)
    cost[0,0]=0
    value,*_ = transport(cost,left,right)
    observed=sum('1' in bits for bits in bitstrings)
    assert marginal <= value <= observed and value == max(count-left[0],count-right[0])
    return dict(epochs=count,marginal=str(Fraction(marginal,count)),banks=str(Fraction(int(value),count)),
                synchronized=str(Fraction(observed,count)),left_counts=left.tolist(),right_counts=right.tolist())


def trial(checkout,binary,native,base,fixture,mode,seed,directory,check_native,source=None):
    source=source if source is not None else checkout/'tests/fixtures'/(fixture+'.trans')
    name=f'{fixture}_{mode}_{seed}'
    work=base/name
    work.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,work/source.name)
    flags=['--circuit',source.name,'--rseed',str(seed),'--trace']
    if mode=='shared':
        flags.append('--use-magic-routing')
    if check_native:
        invoke(native,work,flags,False)
        unchanged=(work/(fixture+'.trace')).read_bytes()
    text=invoke(binary,work,flags,True)
    trace=work/(fixture+'.trace')
    if check_native:
        assert unchanged==trace.read_bytes()
    validation=subprocess.run([sys.executable,str(checkout/'data_processing/check_schedule.py'),trace.name],
                              cwd=work,check=True,capture_output=True)
    assert len(re.findall(rb'^\s*(?:exclusivity|terminals|connectivity|duration|dependencies|magic|completeness|qubits|frame)\s+ok\s*$',
                          validation.stdout,re.M)) == 9
    completed,cycles,volume=map(int,re.search(r'Scheduled (\d+) in (\d+) logical cycles, volume (\d+)',text).groups())
    order=json.loads(re.search(r'QST_ORDER (\[[\d, ]+\])',text).group(1))
    records=[(int(number),bits) for number,bits in re.findall(r'QST_READY (\d+) ([01]+)',text)]
    assert [number for number,_ in records]==list(range(1,cycles+1)) and all(len(bits)==len(order) for _,bits in records)
    labels = {int(words[1]): words[3] for line in trace.read_text().splitlines() if (words:=line.split()) and words[0]=='node' and words[2]=='M'}
    assert set(order)==set(labels)
    low,high=len(order)//4,3*len(order)//4
    if not (low+1<high and high+1<len(order)):
        raise ValueError('Four distinct observation sites are needed')
    columns=[low,low+1,high,high+1]
    summary=trace_rates([''.join(bits[index] for index in columns) for _,bits in records])
    for suffix,content in [('trace',trace.read_bytes()),('ready',('\n'.join(bits for _,bits in records)+'\n').encode()),
                           ('stdout',text.encode()),('check',validation.stdout)]:
        (directory/(name+'.'+suffix+'.gz')).write_bytes(gzip.compress(content,mtime=0))
    return dict(fixture=fixture,mode=mode,seed=seed,completed=completed,cycles=cycles,volume=volume,
                all_ids=order,monitored_ids=[order[index] for index in columns],labels=[labels[order[index]] for index in columns],
                byte_equal_native_trace=check_native,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),**summary)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('scale',choices=['smoke','full'])
    parser.add_argument('checkout',type=Path)
    parser.add_argument('instrumented_binary')
    parser.add_argument('native_binary')
    args=parser.parse_args()
    checkout=args.checkout.resolve()
    assert subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==COMMIT
    out=ROOT/'results/assessment'/args.scale
    directory=out/'puremagic_traces'
    directory.mkdir(parents=True,exist_ok=True)
    full=args.scale=='full'
    if full:
        assert json.loads((out.parent/'smoke/puremagic.json').read_bytes())['complete']
    rows=[]
    with tempfile.TemporaryDirectory(prefix='qst-pure-run-') as base:
        for fixture in (['tiny','small_4q','mixed_8q'] if full else ['tiny']):
            for mode in ['bus','shared']:
                for seed in ([29,31,37,41,43,47] if full else [29]):
                    rows.append(trial(checkout,args.instrumented_binary,args.native_binary,Path(base),fixture,mode,seed,
                                      directory,check_native=seed==29))
    calibration={}
    for cutoff in ([60,80,104] if full else [104]):
        raw=subprocess.check_output([sys.executable,str(checkout/'data_processing/cultivation_model.py'),'--convention','rounds',
                                     '--cutoff',str(cutoff),'--json'],text=True)
        calibration[str(cutoff)]=json.loads(raw,parse_constant=lambda _:None)
    (out/'puremagic.json').write_text(json.dumps(dict(complete=True,commit=COMMIT,calibration=calibration,rows=rows),indent=1)+'\n',encoding='utf-8')
    print(args.scale,len(rows),'native schedules',sum(row['cycles'] for row in rows),'cycles',flush=True)


if __name__=='__main__':
    main()
