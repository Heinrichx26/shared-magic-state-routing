"""Compare a fixed schedule with the best alternative per case under nested loads."""

import argparse
from collections import defaultdict
import json

import numpy as np

from mesh_inputs import extract
from mesh_study import POLICIES,deployment
from phase_service import OUT


def paired(reference,stress,full):
    assert len(reference)==len(stress)
    groups = defaultdict(list)
    differences = []
    selected = []
    for position,(usual,heavy) in enumerate(zip(reference,stress,strict=True)):
        assert all(usual[key]==heavy[key] for key in usual if key!='runs')
        key = (usual['width'],usual['size'],usual['layout'])
        groups[key].append(position)
        contrasts = []
        picked = []
        for record in (usual,heavy):
            times = np.asarray(record['runs'])[:,:,0].mean(0)
            index = int(times[:5].argmin())
            picked.append(index)
            contrasts.extend(100*(1-times[6]/times[[0,4,index,7]]))
        differences.append(contrasts)
        selected.append(picked)
    assert all(len(indices)==4 for indices in groups.values())
    gains = np.asarray(differences)
    strata = defaultdict(list)
    for key,indices in groups.items():
        strata[key[:2]].append(gains[indices].mean(0))
    means = np.array(list(strata.values()))
    rng = np.random.default_rng(665901)
    draws = rng.integers(means.shape[1],size=(3000 if full else 10,*means.shape[:2]))
    resampled = means[np.arange(len(means))[None,:,None],draws].mean((1,2))
    assert np.allclose(means.mean((0,1)),gains.mean(0))
    return dict(groups=len(groups),strata=len(strata),mean=gains.mean(0).tolist(),
                interval=np.percentile(resampled,[2.5,97.5],axis=0).tolist(),
                wins=(gains>0).sum(0).tolist(),ties=(gains==0).sum(0).tolist(),
                worst=gains.min(0).tolist(),selected=selected)


def study(mode):
    reference = json.loads((OUT/f'mesh_study_{mode}.json').read_bytes())
    assert reference['methods']==list(POLICIES) and POLICIES[:5]==('deadline','early','middle','list','refined')
    full = mode=='full'
    work = {}
    stress = []
    for row in reference['records']:
        if row['limit']!=8:
            continue
        width = row['width']
        if width not in work:
            work[width] = extract(width)[0]
        stress.extend(deployment(work[width],width,row['size'],row['kind'],row['layout'],full,not full,.70))
    stats = paired(reference['records'],stress,full)
    print(mode,len(stress),np.round(stats['mean'],4),stats['wins'],np.round(stats['interval'],4),flush=True)
    return dict(verified=True,loads=[.35,.70],contrasts=['deadline','refined','best_of_five','fixed'],
                summary=stats,records=stress)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    mode = parser.parse_args().mode
    if mode=='full':
        assert json.loads((OUT/'mesh_robust_smoke.json').read_bytes())['verified']
    result = study(mode)
    (OUT/f'mesh_robust_{mode}.json').write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
