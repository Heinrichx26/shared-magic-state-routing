"""Fit a shared success probability and infer a pairing from separate pair records."""

import argparse
import json

import numpy as np

from dispatch_policy import controller
from latency_analysis import interval
from latency_clock import MATCHINGS, PAIRS, PERIOD
from latency_layout import load_gz
from latency_paths import ROOT, cohort_dir
from latency_supply import SCENARIOS, population, table
from runtime_closed_loop import digest, pick


def models(counts):
    samples = counts.sum(axis=1)
    mean = (counts[:, 1:3].sum() + 2*counts[:, 3].sum()) / (2*samples.sum())
    product = table(mean, mean, mean**2)
    best_score = 0.
    chosen = [product] * len(PAIRS)
    for partition in MATCHINGS:
        indices = [PAIRS.index(pair) for pair in partition]
        pooled = counts[indices].sum(axis=0)
        joint = max(mean**2, mean - pooled[1:3].sum() / (2*pooled.sum()))
        coupled = table(mean, mean, joint)
        gain = pooled @ np.log(np.maximum(coupled, 1.e-15) / np.maximum(product, 1.e-15))
        score = gain - .5*np.log(samples.sum()) - np.log(len(MATCHINGS))
        if score > best_score:
            best_score = score
            chosen = [coupled if pair in partition else product for pair in PAIRS]
    return [product] * len(PAIRS), chosen


def select(gaps, rules, laws):
    plans = [controller(gaps, rule, law, PERIOD) for rule, law in zip(rules, laws, strict=True)]
    pair = pick([plan[0] for plan in plans])
    return pair, plans[pair][1]


def run(scale):
    base = ROOT/'results/assessment'
    full = scale == 'full'
    if full:
        assert json.loads((base/'smoke/buffer_models.json').read_bytes())['complete']
    source = cohort_dir('full')
    archive = base/'full/dispatch_suite'
    manifest = json.loads((source/'manifest.json').read_bytes())
    calibration = load_gz(source/'calibration.json.gz')
    assert digest(source/'calibration.json.gz') == manifest['calibration_sha256']
    campaigns = manifest['campaigns'] if full else 2
    cases = manifest['rows'] if full else [manifest['rows'][0], manifest['rows'][13], manifest['rows'][28]]
    blocks = np.zeros((len(SCENARIOS), 3, campaigns, 5))
    summaries = []
    for case in cases:
        casepath = source/(case['stem']+'.routes.json.gz')
        assert digest(casepath) == case['routes_sha256']
        spec = load_gz(casepath)
        gaps = np.array(spec['gaps'], np.int64)
        rules = [np.array(rule, np.int8).reshape(-1, 3) for rule in spec['rules']]
        data = np.zeros_like(blocks)
        for item in load_gz(archive/(case['stem']+'.json.gz')):
            setting, assignment, campaign = (item[key] for key in ('setting','assignment','campaign'))
            if campaign >= campaigns:
                continue
            laws = population(SCENARIOS[setting], assignment, manifest['rates'])
            estimates = models(np.array(calibration[f'{setting}/{assignment}/{campaign}']))
            times = [item['means'][index] for index in (4,6,7)]
            for proposal in estimates:
                pair, policy = select(gaps, rules, proposal)
                duration = controller(gaps, rules[pair], laws[pair], PERIOD, 1, policy)[0]
                assert duration >= times[2] - 1.e-6
                times.append(duration)
            data[setting,assignment,campaign] = times
        blocks += data
        summaries.append(dict(circuit=case['circuit'], means=data.mean(axis=(1,2)).tolist()))
    statistics = {}
    for index, setting in enumerate(SCENARIOS):
        sample = blocks[index]
        mean = sample.mean(axis=(0,1))
        comparisons = {}
        for label, reference, alternative in [('fitted',0,1),('ceiling',0,2),('pooled_independence',0,3),
                                               ('paired_domains',0,4),('dependence_at_equal_pooling',3,4),('pooled_ceiling',3,2)]:
            comparisons[label] = dict(percent=100*(1-mean[alternative]/mean[reference]),
                                      interval=interval(sample[:,:,[reference,alternative]],12000,817410+index))
        statistics[setting] = comparisons
    result = dict(complete=True, policies=['individual','joint','known','pooled_individual','inferred_domains'],
                  campaigns=campaigns, cases=summaries, aggregate=blocks.tolist(), statistics=statistics)
    (base/scale/'buffer_models.json').write_text(json.dumps(result, separators=(',',':'))+'\n',encoding='utf-8')
    for setting, values in statistics.items():
        print(setting, {key:round(value['percent'],4) for key,value in values.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke','full'))
    run(parser.parse_args().scale)
