"""Derive Table IV and its headline contrast directly from paired completion times."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def estimates():
    report = json.loads((ROOT / 'results/dependency_full.json').read_bytes())
    assert report['policies'] == ['immediate', 'states', 'fixed_pairs', 'fixed_split']
    labels = ('Independent', 'Complementary', 'Persistent')
    rows = []
    contrasts = []
    for model, label in enumerate(labels):
        for risk in (0., .05):
            cases = [case for case in report['records'] if (case['model'], case['risk']) == (model, risk)]
            assert len({(case['ports'], case['name']) for case in cases}) == len(cases) == 14
            times = np.asarray([case['times'] for case in cases], dtype=float)
            assert times.shape == (14, 48, 4) and np.min(times) > 0
            totals = times.sum(axis=1)
            savings = 100 * (totals[:, :1] - totals[:, 1:]) / totals[:, :1]
            states, pairs, split = savings.mean(axis=0)
            difference = float((savings[:, 1] - savings[:, 0]).mean())
            summary, = [row for row in report['aggregate'] if (row['model'], row['risk']) == (model, risk)]
            np.testing.assert_allclose([states, pairs, split, difference], summary['mean'], rtol=0, atol=1e-10)
            assert pairs > max(states, split)
            rows.append((label if not risk else '', f'{risk:.0%}', f'{states:.2f}', f'{split:.2f}', f'{pairs:.2f}'))
            contrasts.append(difference)
    return rows, (f'{min(contrasts):.2f}', f'{max(contrasts):.2f}')


def write_table():
    rows, interval = estimates()
    lines = []
    for label, risk, states, split, pairs in rows:
        lines.append(' & '.join([label, risk.replace('%', r'\%'), states, split, r'\textbf{' + pairs + '}']) + r'\\')
    destination = ROOT / 'article' / 'distributed-rows.tex'
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = '\n'.join(lines)
    destination.write_text(r'\newcommand{\placementRows}{%' + '\n' + body + '%\n}\n', encoding='utf-8')
    print('Table IV: six rows from raw paired durations; contrast in percentage points:', *interval)
    report = json.loads((ROOT/'results/heldout_full.json').read_bytes())
    records = report['records']
    assert len(records) == 168 and sum(len(row['masks'])-1 for row in records) == 5160
    assert sum(row['policy']['analytic'] == row['policy']['best'] for row in records) == 119
    lines = []
    for method, label in [('uniform','Uniform'),('volume','Pair consumption'),('degree','Remote gate count'),
                          ('local','Local search'),('search','Full training search'),('analytic','Waiting time')]:
        fields = [label]
        for subset in ('equal','unequal','all'):
            reductions = []
            for row in records:
                if subset != 'all' and (subset == 'equal') != (row['profile'] == 0):
                    continue
                durations = np.mean(row['test'], axis=1)
                masks = row['masks']
                cost = (np.mean([duration for mask, duration in zip(masks, durations)
                                 if mask >= 0 and mask.bit_count() == row['count']]) if method == 'uniform'
                        else durations[masks.index(row['policy'][method])])
                reductions.append(100*(1-cost/durations[masks.index(0)]))
            score = np.mean(reductions)
            assert abs(score-report['summary'][subset][method+'_vs_states']['mean']) < 1e-9
            text = f'{score:.2f}'
            fields.append(r'\textbf{'+text+'}' if method == 'analytic' else text)
        lines.append(' & '.join(fields)+r'\\')
    body = '\n'.join(lines)
    (destination.parent/'design-rows.tex').write_text(r'\newcommand{\designRows}{%'+'\n'+body+'%\n}\n', encoding='utf-8')
    mixed = json.loads((ROOT/'results/mixed_service_full.json').read_bytes())
    final = json.loads((ROOT/'results/validation_full.json').read_bytes())
    lines = []
    for row in mixed['summary']:
        hub, degree, priority, cost = row['mean'][:4]
        lines.append(' & '.join([str(row['ports']),f"{row['repeat']:g}",f'{hub:.2f}',r'\textbf{'+f'{degree:.2f}'+'}',
                                 f'{priority:.2f}',f'{-cost:.2f}'])+r'\\')
    shared = r'\newcommand{\sharedRows}{%'+'\n'+'\n'.join(lines)+'%\n}\n'
    lines = []
    methods = [('uniq','Zhong et al.'),('lar','Dou et al.'),('chen','Chen et al.'),
               ('anneal','Thermal search'),('surrogate','Surrogate search')]
    for tag,label in methods:
        values = [final['summary'][width][tag+suffix]['mean'] for width in ('8','16') for suffix in ('','_swap')]
        fields = [r'\textbf{'+f'{val:.2f}'+'}' if index%2 else f'{val:.2f}' for index,val in enumerate(values)]
        lines.append(' & '.join([label,*fields])+r'\\')
    methods = r'\newcommand{\frontierRows}{%'+'\n'+'\n'.join(lines)+'%\n}\n'
    (destination.parent/'network-rows.tex').write_text(shared+methods,encoding='utf-8')


if __name__ == '__main__':
    write_table()
