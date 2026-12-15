"""Paired multi-slot experiments, absolute completion contrasts and queue checks."""

import argparse
import json

import numpy as np

from frontier import circuit, remap
from horizon_queue import schedule, FULL, CONSERVATIVE, SELECTIVE
from paired_bank import oracle
from replay import OUT
from request_queue import EXACT, FIRST, replay
from request_study import supply_trace


def paired(graph, capacity, installed, stream, lifetime):
    ids = np.flatnonzero(graph[0]<0)
    schedules = [schedule(*graph,capacity,installed,*stream,lifetime,policy)
                 for policy in (FULL,CONSERVATIVE,SELECTIVE)]
    for slots,release,finish in schedules:
        reference = oracle(graph[0],release,capacity,installed,*stream,lifetime)
        assert np.array_equal(reference[ids],finish[ids])
        assert finish.max()+1==slots
    if lifetime==1:
        existing = replay(*graph,capacity,installed,*stream,EXACT)
        assert all(np.array_equal(current,previous) for current,previous in zip(schedules[2],existing[:3]))
    priority = replay(*graph,capacity,installed,*stream,FIRST)[:3] if lifetime==1 else None
    timing = []
    for comparison in schedules[:2]+([priority] if priority is not None else []):
        release_change = schedules[2][1][ids]-comparison[1][ids]
        completion_change = schedules[2][2][ids]-comparison[2][ids]
        wait_change = completion_change-release_change
        assert int(completion_change.sum())==int(release_change.sum()+wait_change.sum())
        timing.append([int((completion_change<0).sum()),int((completion_change==0).sum()),
                       int((completion_change>0).sum()),int(release_change.sum()),int(wait_change.sum()),
                       int(completion_change.sum()),int(comparison[2][ids].sum()+len(ids))])
    return [int(item[0]) for item in schedules],timing


def summary(records,full):
    result = []
    for lifetime in (1,2,4):
        selected = [row for row in records if row['life']==lifetime]
        cells = sorted({(row['ports'],row['trial']) for row in selected})
        draws = sorted({row['draw'] for row in selected})
        matrix = []
        for width,trial in cells:
            rowmeans = []
            for draw in draws:
                batch = [row for row in selected if (row['ports'],row['trial'],row['draw'])==(width,trial,draw)]
                times = np.asarray([row['slots'] for row in batch])
                rowmeans.append(100*(1-times[:,2:3]/times[:,:2]).mean(0))
            matrix.append(rowmeans)
        matrix = np.array(matrix)
        random = np.random.default_rng(451207)
        indices = random.integers(len(draws),size=(3000 if full else 50,len(cells),len(draws)))
        boot = matrix[np.arange(len(cells))[None,:,None],indices].mean((1,2))
        saved = np.vstack([matrix.mean((0,1)),np.quantile(boot,[.025,.975],axis=0)]).T
        totals = np.array([row['changes'] for row in selected],dtype=np.int64).sum(0)
        count = sum(row['count'] for row in selected)
        assert np.all(totals[:,:3].sum(1)==count)
        if full:
            assert len(selected)==1536 and count==3630592 and len(cells)==8 and len(draws)==8
        report = dict(life=lifetime,runs=len(selected),count=count,saved=saved.tolist(),
                      win_by_layout=matrix.mean(1).tolist(),matched=totals.tolist())
        print('Life',lifetime,'runs',len(selected),'N',count,'savings',saved.round(4),
              'absolute earlier/tied/later %',np.round(100*totals[:,:3]/count,3),
              'release/wait/finish per ID',np.round(totals[:,3:6]/count,3),
              'mean completion reduction %',np.round(-100*totals[:,5]/totals[:,6],3),flush=True)
        result.append(report)
    return result


def study(stage):
    full = stage=='full'
    if full:
        assert json.loads((OUT/'horizon_study_smoke.json').read_bytes())['verified']
    inputs = json.loads((OUT/f'frontier_{stage}.json').read_bytes())['records']
    designs = json.loads((OUT/f'validation_{stage}.json').read_bytes())['records']
    original = json.loads((OUT/f'paired_bank_{stage}.json').read_bytes())['records']
    records = []
    for layout,design in zip(inputs,designs,strict=True):
        keys = ('name','ports','trial','repeat')
        assert all(layout[key]==design[key] for key in keys)
        name,ports,trial,repeat = [layout[key] for key in keys]
        graph,operations = circuit(name)[:2]
        label = design['selected']['critical']
        if label in design['paths']:
            groups,mask = design['paths'][label]
        else:
            plan = layout['methods'][label]
            groups,mask = plan['groups'],plan['mask']
        mapped = remap(graph,operations,groups)
        capacity = ports-2*mask.bit_count()
        for law in ('independent','branches'):
            for draw in range(8 if full else 1):
                initial = original[len(records)//3]
                assert all(initial[key]==layout[key] for key in keys)
                assert initial['law']==law and initial['draw']==draw
                length = 16384
                while True:
                    stream = supply_trace(ports,layout['rates'],repeat,[178301,ports,trial,draw],length,law)
                    try:
                        values = [paired(mapped,capacity,mask,stream,life) for life in (1,2,4)]
                        break
                    except ValueError as error:
                        if 'Insufficient input' not in str(error) or length>=1048576:
                            raise
                        length *= 2
                assert values[0][0][0]==initial['values'][3][0] and values[0][0][2]==initial['values'][6][0]
                for life,(slots,changes) in zip((1,2,4),values,strict=True):
                    records.append(dict(name=name,ports=ports,trial=trial,repeat=repeat,draw=draw,law=law,
                                        life=life,count=initial['count'],slots=slots,changes=changes))
        if len(records)%768==0:
            print('Completed',len(records),flush=True)
    return dict(verified=True,policies=['full','optimistic','selective'],comparisons=['full','optimistic','priority_at_one'],
                fields=['earlier','tied','later','release_shift','wait_shift','finish_shift','baseline_finish_sum'],
                summary=summary(records,full),records=records)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    data = study(mode)
    (OUT/f'horizon_study_{mode}.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
