"""Independent audit of the paired studies and reproducible contrasts for the manuscript."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[1]/'results'


def read(label, mode):
    payload = json.loads((OUT/f'{label}_{mode}.json').read_bytes())
    assert payload['verified']
    return payload


def grouped(rows, repeats, key, fields):
    groups = sorted({tuple(row[field] for field in fields) for row in rows})
    each = np.array([np.mean([key(row) for row in rows if tuple(row[field] for field in fields)==group],axis=0)
                     for group in groups])
    random = np.random.default_rng(174855)
    bootstrap = each[random.integers(len(groups),size=(repeats,len(groups)))].mean(1)
    return np.vstack([each.mean(0),np.quantile(bootstrap,[.025,.975],axis=0)]).T.tolist()


def audit(mode):
    full = mode=='full'
    repeats = 3000 if full else 50
    study = read('request_study',mode)
    rows = study['records']
    policies = ('gate','aggregate','priority','deadline')
    table = []
    for position,policy in enumerate(policies):
        batch = rows[position::4]
        waits = Counter()
        for row in batch:
            assert row['policy']==policy and row['depth']+row['blocking']==row['slots']
            assert sum(row['wait'])==sum(row['target'])==sum(row['lag'])==row['requests']
            assert sum(entry[2] for entry in row['modules'])==sum(row['lag'][1:])==row['late']
            assert sum(entry[3] for entry in row['modules'])==sum(index*value for index,value in enumerate(row['wait']))
            waits.update(dict(enumerate(row['wait'])))
        total = sum(waits.values())
        hist = np.cumsum([waits[index] for index in range(max(waits)+1)])
        median,tail,extreme = np.searchsorted(hist,np.array([.5,.95,.99])*total).tolist()
        late = sum(row['late'] for row in batch)
        table.append([policy,total,late,100*late/total,median,tail,extreme,
                      100*np.mean([row['slots']/row['gate_slots']-1 for row in batch])])
    print('Request table',table,flush=True)
    paired = []
    for index in range(0,len(rows),4):
        block = rows[index:index+4]
        for key in ('name','ports','trial','draw','repeat','life','regime','layout','capacity','requests'):
            assert len({row[key] for row in block})==1
        paired.append(dict(ports=block[0]['ports'],trial=block[0]['trial'],draw=block[0]['draw'],
                           gain=[100*(block[3]['slots']/row['slots']-1) for row in block[:3]]))
    prices = grouped(paired,repeats,lambda row:row['gain'],('ports','trial','draw'))
    print('Fresh benchmark contrasts',np.round(prices,4),flush=True)
    stronger = read('paired_bank',mode)
    protected = (3,4,6)
    for item in stronger['records']+stronger['fixed']:
        for index in protected:
            time,late,early,wait,target,maximum = item['values'][index]
            assert late==early==0 and wait==target and 1<=maximum<=time
    cells = []
    for width in (8,16):
        for law in ('independent','branches'):
            batch = [row for row in stronger['records'] if row['ports']==width and row['law']==law]
            values = np.array([row['values'] for row in batch])
            counts = sum(row['count'] for row in batch)
            reduction = grouped(batch,repeats,lambda row:[100*(1-row['values'][6][0]/row['values'][baseline][0])
                                                           for baseline in (3,4,5,0)],('trial','draw'))
            cells.append(dict(ports=width,law=law,requests=counts,late=values[:,:,1].sum(0).tolist(),saving=reduction))
            print('Bank',width,law,counts,np.round(100*values[:,:,1].sum(0)/counts,3),np.round(reduction,3),flush=True)
    fixed = []
    for share in sorted({row['share'] for row in stronger['fixed']}):
        batch = [row for row in stronger['fixed'] if row['share']==share]
        assert all(len({entry[4] for entry in row['values']})==1 for row in batch)
        rates = grouped(batch,repeats,lambda row:[100*row['values'][idx][1]/row['count'] for idx in (1,5,6)],('trial',))
        fixed.append(dict(share=share,late=rates))
        print('Fixed',share,np.round(rates,3),flush=True)
    exact = np.array(read('schedule_study',mode)['exact'])
    assert np.all(exact[:,3]>=exact[:,4]) and np.all(exact[:,4]>=exact[:,5])
    print('Optimal',sum(exact[:,3]==exact[:,5]),len(exact),'mean/worst relative excess',
          100*(exact[:,3]/exact[:,5]-1).mean(),100*(exact[:,3]/exact[:,5]-1).max())
    if full:
        assert len(paired)==3240 and table[-1][1:3]==[4906008,0]
        assert len(stronger['records'])==1536 and sum(row['requests'] for row in cells)==3630592
        assert len(stronger['fixed'])==640 and len(exact)==256
    return dict(verified=True,table=table,prices=prices,cells=cells,fixed=fixed)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    stage = parser.parse_args().mode
    if stage=='full':
        assert read('service_summary','smoke')['verified']
    (OUT/f'service_summary_{stage}.json').write_text(json.dumps(audit(stage),indent=1),encoding='utf-8')
