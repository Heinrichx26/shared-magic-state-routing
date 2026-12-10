"""Evaluate frozen recording choices on newly generated native scheduler runs."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from puremagic_study import COMMIT, trial
from recording_choice import WIDTHS, as_masks, geometric_distance, guarantee, trace_profiles
from flat_capacity import flat_rank
from telemetry_study import ROOT


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def freeze(case):
    options = case['candidates']
    distance = [geometric_distance(option, case['coordinates']) for option in options]
    score = list(map(Fraction, case['calibration_scores']))
    policies = {key: case[key] for key in ('listed', 'nearest', 'selected', 'transfer')}
    for key in ('listed', 'nearest'):
        budget = distance[options.index(policies[key])]
        best = min((index for index, length in enumerate(distance) if length <= budget),
                   key=lambda index: (-score[index], distance[index], options[index]))
        policies['cap_' + key] = options[best]
    return policies


def intervals(rows):
    generator = np.random.default_rng(7128501)
    design = sorted({(row['circuit'], row['mode']) for row in rows})
    results = {}
    comparisons = [('selected','nearest'), ('cap_listed','listed'), ('cap_nearest','nearest'),
                   ('transfer','nearest'), ('selected','synchronized')]
    if 'rotating' in rows[0]['service']:
        comparisons += [('rotating','nearest'),('rotating','selected'),('rotating_list','listed'),('rotating_short','nearest')]
    for selected, reference in comparisons:
        resampled = np.zeros((20000, 2))
        for key in design:
            block = [[float(Fraction(row['service'][metric])) for metric in (selected, reference)]
                     for row in rows if (row['circuit'],row['mode']) == key]
            choices = generator.integers(len(block), size=(len(resampled), len(block)))
            resampled += np.asarray(block)[choices].sum(axis=1)
        valid = resampled[:, 1] > 0
        if valid.any():
            results[selected + '/' + reference] = np.quantile(resampled[valid, 0]/resampled[valid, 1], [.025,.975]).tolist()
    return results


def run(options):
    scale = options.scale
    directory = ROOT/'results/assessment'/scale
    full = scale == 'full'
    prefix = 'rotating' if options.rotating else 'frozen'
    if full:
        assert json.loads((directory.parent/'smoke'/(prefix+'_replay.json')).read_bytes())['complete']
    current = json.loads((directory.parent/'full/recording_choice.json').read_bytes())['cases']
    selected = sorted((case for case in current if full or (case['circuit']=='mixed_8q' and case['mode']=='bus')),
                      key=lambda c: (c['circuit'],c['mode']))
    frozen = {case['circuit'] + ':' + case['mode']: freeze(case) for case in selected}
    seed_offset = (1761111 if full else 1793181) if options.rotating else (961111 if full else 993181)
    if options.rotating:
        policies = {item['circuit']+':'+item['mode']:item['policies'] for item in json.loads((directory/'partial_calibration.json').read_bytes())['cases']}
        for key in frozen:
            frozen[key].update(policies[key])
    plan = [(case, seed_offset + 101*index + repeat) for index, case in enumerate(selected)
            for repeat in range(12 if full else 1)]
    manifest = directory/(prefix+'_runs.json')
    traces = directory/(prefix+'_traces')
    if options.checkout:
        assert options.instrumented and options.native
        checkout = options.checkout.resolve()
        assert subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip() == COMMIT
        traces.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='qst-held-', ignore_cleanup_errors=True) as temporary:
            def generate(job):
                case, seed = job
                name = case['circuit']
                source = None if name in WIDTHS else ROOT/'data/compiled_arithmetic'/(name+'.trans')
                return trial(checkout,options.instrumented,options.native,Path(temporary),name,case['mode'],seed,
                             traces, (seed - seed_offset) % 101 == 0, source=source)
            with ThreadPoolExecutor(max_workers=2) as workers:
                records = list(workers.map(generate, plan))
        manifest.write_text(json.dumps(dict(commit=COMMIT, policies_sha256=digest(frozen), rows=records), separators=(',', ':'))+'\n',encoding='utf-8')
    source = json.loads(manifest.read_bytes())
    assert source['commit']==COMMIT and source['policies_sha256']==digest(frozen) and len(source['rows'])==len(plan)
    rows, totals = [], Counter()
    for (case, seed), row in zip(plan, source['rows']):
        name, mode = case['circuit'],case['mode']
        assert (row['fixture'],row['mode'],row['seed'])==(name,mode,seed) and seed not in {r['seed'] for r in case['rows']}
        profile = trace_profiles(directory, traces.name, row, case['qubits'], 8, False)
        assert profile['outputs']==case['outputs']
        service = {key: guarantee(profile,as_masks(pairs)) for key,pairs in frozen[name+':'+mode].items()}
        service['individual'] = guarantee(profile,tuple(1<<index for index in range(8)))
        service['synchronized'] = sum(number*flat_rank(flats,ready) for flats,counts in profile['strata'] for ready,number in counts.items())
        assert all(service['individual'] <= value <= service['synchronized'] for value in service.values())
        totals.update(service)
        rows.append(dict(circuit=name,mode=mode,seed=seed,cycles=profile['cycles'],service={key:str(v) for key,v in service.items()}))
    output = dict(complete=True,commit=COMMIT, frozen=frozen, policies_sha256=digest(frozen), schedules=len(rows),
                  cycles=sum(row['cycles'] for row in rows), totals={key:str(v) for key,v in totals.items()},
                  bootstrap_ratio_95=intervals(rows),rows=rows)
    (directory/(prefix+'_replay.json')).write_text(json.dumps(output,indent=1)+'\n',encoding='utf-8')
    print(output['schedules'],output['cycles'],output['totals'],output['bootstrap_ratio_95'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale',choices=['smoke','full'])
    parser.add_argument('--checkout',type=Path)
    parser.add_argument('--instrumented')
    parser.add_argument('--native')
    parser.add_argument('--rotating', action='store_true')
    run(parser.parse_args())
