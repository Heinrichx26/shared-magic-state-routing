"""Complete Fourier circuits with common synthesized rotations and link realizations."""

import argparse
import json

import numpy as np

from mesh_inputs import extract,WIDTHS
from mesh_service import execute,fabric,paths,preparation,releases,trace
from mesh_windows import schedules,verify_windows
from phase_network import partition
from phase_service import OUT


POLICIES = ('deadline','early','middle','list','refined','count','window','fixed','static_list')
CONTRASTS = {'deadline':(6,0),'matched':(6,1),'midpoint':(6,2),'list':(6,3),'refined':(6,4),'count':(5,0),
             'refinement':(6,5),'multipath':(6,7),'static':(7,8)}


def prepare(work,width,size,kind,layout,limits):
    local = partition(width,size,layout)
    owner = np.asarray([next(site for site,mask in enumerate(local) if mask>>wire&1) for wire in range(width)],np.int64)
    edges = fabric(size,kind)
    seed = [61942,width,size,int(kind=='cube'),layout]
    rates = np.random.default_rng(seed).permutation(np.resize([.1,.2,.4,.7],len(edges)))
    graph = paths(work,owner,size,edges,rates)
    immediate,peak = preparation(graph,1)
    scenarios = []
    programs = []
    bound = 0
    for limit in limits:
        routes,peak = preparation(graph,limit)
        timing,quality = schedules(work,owner,limit,size)
        keys = ('latest','latest','midpoint','list','list_plus','interval','interval_plus','interval_plus','list_plus')
        plans = [(immediate if index==0 else routes,releases(work,owner,timing[key],1 if index==0 else limit),index<7)
                 for index,key in enumerate(keys)]
        programs.append(plans)
        scenarios.append(dict(width=width,size=size,kind=kind,layout=layout,limit=limit,peak=peak,edges=len(edges),
                              pairs=len(graph[0]),flexible=int((graph[0][:,3]>1).sum()),work=quality,runs=[]))
        bound = max(bound,max(quality['scores'].values()))
    return owner,rates,seed,programs,scenarios,bound+320*width+8192


def deployment(work,width,size,kind,layout,full,enforce=False,load=.35):
    owner,rates,seed,programs,scenarios,length = prepare(work,width,size,kind,layout,(8,16))
    for trial in range(8 if full else 2):
        calendar = trace(rates,seed+[trial,493],length,load)
        for plans,row in zip(programs,scenarios,strict=True):
            samples = []
            for index,(route,ordered,multiple) in enumerate(plans):
                duration,diverted,peak = execute(calendar,owner,size,*route,*ordered,multiple,enforce or trial==0 or index==6)
                assert duration>=row['work']['lower'] and (multiple or diverted==0)
                samples.append([duration,diverted,peak])
            row['runs'].append(samples)
        assert scenarios[0]['runs'][-1][0]==scenarios[1]['runs'][-1][0]
    return scenarios


def summary(rows):
    samples = np.asarray([row['runs'] for row in rows],float)
    durations = samples[:,:,:,0].mean(1)
    first,second = np.array(list(CONTRASTS.values())).T
    gains = 100*(1-durations[:,first]/durations[:,second])
    labels = [(row['width'],row['size'],row['layout'],row['kind']) for row in rows]
    unique = sorted(set(labels))
    groups = np.array([unique.index(label) for label in labels])
    rng = np.random.default_rng(51298)
    draws = []
    for batch in range(30):
        selected = rng.integers(len(unique),size=(100,len(unique)))
        weights = (selected[:,:,None]==np.arange(len(unique))).sum(1)[:,groups]
        draws.extend((weights@gains)/weights.sum(1)[:,None])
    lower = np.array([row['work']['lower'] for row in rows])
    planned = np.array([row['work']['scores']['interval_plus'] for row in rows])
    return dict(cases=len(rows),average=gains.mean(0).tolist(),interval=np.percentile(draws,[2.5,97.5],axis=0).tolist(),
                wins=(gains>0).sum(0).tolist(),ties=(gains==0).sum(0).tolist(),traffic=sum(row['pairs'] for row in rows),
                diverted=float(samples[:,:,6,1].mean(1).sum()),mean_slots=durations.mean(0).tolist(),
                total=(100*(1-durations[:,first].sum(0)/durations[:,second].sum(0))).tolist(),
                excess=100*(planned/lower-1).mean(),worst=100*(planned/lower-1).max())


def study(full):
    checks = verify_windows(full)
    rows = []
    for width in WIDTHS if full else (18,63):
        work,metadata = extract(width)
        for size in (8,16,32,64) if full else (8,):
            if size>width:
                continue
            for kind in ('grid','cube'):
                for draw in range(31,34) if full else (24,):
                    batch = deployment(work,width,size,kind,draw,full,not full)
                    rows.extend(batch)
                print(width,size,kind,np.round(summary(rows[-(6 if full else 2):])['average'],2),flush=True)
    stats = {}
    for label in ('all','grid','cube','8','16','32','64','n18','n29','n63','n160','cap8','cap16'):
        group = [row for row in rows if label in ('all',row['kind'],str(row['size']),'n'+str(row['width']),'cap'+str(row['limit']))]
        if group:
            stats[label] = summary(group)
    print('All',len(rows),np.round(stats['all']['average'],3),stats['all']['excess'],flush=True)
    return dict(verified=True,checks=checks,methods=POLICIES,comparisons=CONTRASTS,summary=stats,records=rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'mesh_study_smoke.json').read_bytes())['verified']
    result = study(mode=='full')
    (OUT/f'mesh_study_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
