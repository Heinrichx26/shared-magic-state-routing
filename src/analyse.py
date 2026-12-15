"""Aggregate the fixed design grid and resample entire paired streams within cells."""

import argparse
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / 'results'


def summarize(rows, rng, repetitions):
    values = np.asarray([row['observations'] for row in rows], dtype=float)
    cells, streams, methods = values.shape
    mean = values.mean(axis=1)
    differences = 100 * (1 - mean[:, -1:] / mean)
    draws = np.zeros((repetitions, methods))
    blocks = {number: rng.integers(streams, size=(repetitions, streams))
              for number in sorted({row['number'] for row in rows})}
    for cell, row in zip(values, rows):
        indices = blocks[row['number']]
        times = cell[indices].mean(axis=1)
        draws += 100 * (1 - times[:, -1:] / times) / cells
    assert np.isfinite(draws).all() and np.all(draws[:, -1] == 0)
    return dict(cells=cells, streams=streams, reduction=differences.mean(axis=0).tolist(),
                interval=np.quantile(draws, [.025, .975], axis=0).T.tolist(),
                wins=(differences > 1e-10).sum(axis=0).tolist(), losses=(differences < -1e-10).sum(axis=0).tolist(),
                ties=(abs(differences) <= 1e-10).sum(axis=0).tolist(),
                min_effect=differences.min(axis=0).tolist(), max_effect=differences.max(axis=0).tolist())


def report(full):
    base = json.loads((OUTPUT / ('replay_full.json' if full else 'replay_smoke.json')).read_bytes())
    policies = np.array([np.array(row['bounds'])[:, 0] for row in base['policies']])
    assert np.min(policies[:, -1:] - policies) > -3e-7
    rng = np.random.default_rng(173204)
    content = dict(verified=True, methods=base['methods'], supply={},
                   max_gain=(100 * (policies[:, -1:] / policies - 1)).max(axis=0).tolist())
    for label in ['independent', 'mixed', 'adverse', 'persistent']:
        samples = [row for row in base['timed'] if row['model'] == label]
        rates = np.array([np.sum(row['counts'], axis=0) for row in base['saturation'] if row['model'] == label])
        intervals = summarize(samples, rng, 3000 if full else 100)
        intervals['offline_share'] = (100 * rates[:, :-1] / rates[:, -1:]).mean(axis=0).tolist()
        for local in (1, 10) if full else (1,):
            grouped = [row for row in samples if row['local'] == local]
            values = np.asarray([row['observations'] for row in grouped]).mean(axis=1)
            intervals[str(local)] = (100 * (1 - values[:, -1] / values[:, 0])).mean()
        content['supply'][label] = intervals
        print(label, 'time', np.round(intervals['reduction'], 4), 'interval', np.round(intervals['interval'][0], 4),
              'offline %', np.round(intervals['offline_share'], 3), 'local', intervals['1'], intervals.get('10'))
    print('Maximum same-design gains', content['max_gain'])
    return content


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'full'])
    scale = parser.parse_args().mode
    if scale == 'full':
        assert json.loads((OUTPUT / 'stats_smoke.json').read_bytes())['verified']
    (OUTPUT / f'stats_{scale}.json').write_text(json.dumps(report(scale == 'full'), indent=1), encoding='utf-8')
