"""Check saved designs and timings with standard-library arithmetic only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'results'


def read(tag,mode):
    return json.loads((RESULTS/f'{tag}_{mode}.json').read_bytes())


def identity(record):
    return record['name'],record['ports'],record['trial'],record['repeat']


def check_effect(archive,mode):
    tables = read(archive,mode)
    focus = 'critical' if archive=='validation' else 'alternating'
    source = {identity(row):row for row in read('frontier',mode)['records']}
    assert len(source)==len(tables['records']) == (96 if mode=='full' else 4)
    stats = defaultdict(list)
    for record in tables['records']:
        original = source[identity(record)]
        ports = record['ports']
        width = int(record['name'].split('_n')[1])
        for row in original['methods'].values():
            assert row['mask'].bit_count()==original['count']
            assert len(row['groups'])==width
            occupancy = Counter(row['groups'])
            assert set(occupancy)==set(range(ports))
            assert max(occupancy.values())-min(occupancy.values())<=1
        for assignment,mask in record['paths'].values():
            assert mask.bit_count()==original['count']
            assert Counter(assignment)==Counter(original['methods']['joint_swap']['groups'])
        pools = {'portfolio':['uniq_swap','lar_swap','chen_swap','anneal_swap','surrogate_swap','joint_swap'],
                 'critical':['joint_swap']+['path_'+str(scale) for scale in (1,4,16,64,256)],
                 'alternating':['joint_swap']+['cycle_'+str(scale) for scale in (1,4,16,64,256)]}
        for family,chosen in record['selected'].items():
            assert chosen==min(pools[family],key=lambda key:sum(record['pilots'][key]))
            assert all(len(record['pilots'][key])==(8 if mode=='full' else 2) for key in pools[family])
            if chosen in record['times']:
                assert record['times'][family]==record['times'][chosen]
        for name,times in record['times'].items():
            assert min(times)>0 and len(times)==(32 if mode=='full' else 4)
            stats[ports,name].append(100*(sum(times)-sum(record['times'][focus]))/sum(times))
    for (ports,key),values in stats.items():
        entry = tables['summary'][str(ports)][key]
        assert isclose(mean(values),entry['mean'],abs_tol=1e-9)
        assert sum(item>0 for item in values)==entry['wins']
    return len(stats)


def run(mode):
    for item in read('public_inputs',mode)['records']:
        for extension,key in [('.qasm','original'),('.cliffordt.qasm','expanded')]:
            assert sha256((ROOT/'data/large'/(item['name']+extension)).read_bytes()).hexdigest()==item[key]
    data = read('mixed_service',mode)
    checks = 0
    breaches = 0
    for group in data['summary']:
        cases = [row for row in data['records'] if row['ports']==group['ports'] and row['repeat']==group['repeat']]
        contrasts = defaultdict(list)
        for case in cases:
            totals = defaultdict(Counter)
            for row in case['raw']:
                checks += 1
                breaches += int(row['values'][4][1]>0)
                for index,entry in enumerate(row['values']):
                    assert entry[0]>0
                    if index!=4:
                        assert entry[1]<=(2 if index==5 else 0)
                    totals[row['name']][index] += entry[0]
            for times in totals.values():
                for index,(first,second) in enumerate(data['comparisons']):
                    contrasts[index].append(100*(times[second]-times[first])/times[second])
        for index,values in contrasts.items():
            assert isclose(mean(values),group['mean'][index],abs_tol=1e-9)
    if mode=='full':
        assert (checks,breaches)==(4224,4145)
    return dict(verified=True,runs=checks,breaches=breaches,contrasts=sum(check_effect(tag,mode) for tag in ('validation','alternating')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert read('recount','smoke')['verified']
    result = run(mode)
    print(result)
    (RESULTS/f'recount_{mode}.json').write_text(json.dumps(result,indent=1),encoding='utf8')
