import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]


def read_results(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if not manifest['complete']:
        raise RuntimeError('The experiment has not written its completion manifest.')
    data = {}
    for name, info in manifest['results'].items():
        source = directory / name
        payload = source.read_bytes()
        if info['sha256'] != sha256(payload).hexdigest():
            raise ValueError(f'Result checksum mismatch: {source}')
        text = payload.decode('utf-8')
        rows = [json.loads(line) for line in text.splitlines()] if source.suffix == '.jsonl' else json.loads(text)
        if len(rows) != info['count']:
            raise ValueError(f'Result length mismatch: {source}')
        data[source.stem] = rows
    return data


def interval(values):
    sample = np.asarray(values, dtype=float)
    mean = float(sample.mean())
    margin = float(t.ppf(.975, len(sample) - 1) * sample.std(ddof=1) / np.sqrt(len(sample))) if len(sample) > 1 else 0.
    return dict(mean=mean, lower=mean - margin, upper=mean + margin, seeds=len(sample))


def groups(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in fields)].append(row)
    return grouped


def summarize(data):
    queues = []
    for (scenario, policy), runs in groups(data['queues'], ('name', 'policy')).items():
        metrics = ('mean_queue', 'backlog_growth', 'throughput', 'p95_wait_completed', 'idle_port_epochs_per_frame')
        queues.append(dict(name=scenario, policy=policy, load=runs[0]['load'],
                           **{metric: interval([row[metric] for row in runs if row[metric] is not None])
                              for metric in metrics if any(row[metric] is not None for row in runs)}))

    circuits = []
    circuit_groups = groups(data['circuits'], ('name', 'policy'))
    for (scenario, policy), runs in circuit_groups.items():
        oldest = {row['seed']: row for row in circuit_groups[(scenario, 'oldest')]}
        assert len(oldest) == len(runs) == len({row['seed'] for row in runs})
        for row in runs:
            other = oldest[row['seed']]
            assert (row['benchmarks'], row['offsets'], row['delivered']) == (other['benchmarks'], other['offsets'], other['delivered'])
        makespan = [100 * (row['makespan'] / oldest[row['seed']]['makespan'] - 1) for row in runs]
        idle = [row['idle_port_epochs'] - oldest[row['seed']]['idle_port_epochs'] for row in runs]
        circuits.append(dict(name=scenario, policy=policy, relative_makespan_percent=interval(makespan),
                             idle_difference=interval(idle), makespan=interval([row['makespan'] for row in runs]),
                             idle_port_epochs=interval([row['idle_port_epochs'] for row in runs]),
                             mean_slowdown=interval([row['mean_slowdown'] for row in runs])))

    routing = []
    for (programs, scenario), runs in groups(data['routing_effort'], ('programs', 'scenario')).items():
        compared = [row for row in runs if row['plain_scans']]
        routing.append(dict(programs=programs, scenario=scenario,
                            scan_savings=interval([100 * (1 - row['scans'] / row['plain_scans']) for row in compared]),
                            median_time_ratio=float(np.median([row['microseconds'] / row['plain_us'] for row in compared]))))

    budget = data.get('placement_stress')
    if budget:
        budget = budget.copy()
        budget['standalone_gap_percent'] = float(100 * (Fraction(budget['upper']) / Fraction(budget['lower']) - 1))
        shortlist = next(row for row in data['portfolios'] if row['case'] == 'three_banks' and row['budget'] == budget['budget'])
        assert {tuple(tile) for tile in shortlist['best_portfolio']} <= {tuple(tile) for tile in budget['candidates']}
        feasible = Fraction(shortlist['exact'])
        assert feasible <= Fraction(budget['upper'])
        budget['combined_lower'] = str(max(feasible, Fraction(budget['lower'])))
        budget['combined_upper'] = budget['upper']
        budget['shortlist_solution'] = shortlist['best_portfolio']

    return dict(queues=queues, circuits=circuits, routing=routing, placement_budget=budget)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', nargs='?', default='full', choices=('smoke', 'full'))
    options = parser.parse_args()
    directory = ROOT / 'results' / options.scale
    summary = summarize(read_results(directory))
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if summary['placement_budget']:
        proof = summary['placement_budget']
        print('Combined placement interval:', proof['combined_lower'], proof['combined_upper'])
    print('Summarized', len(summary['queues']), 'queue groups and', len(summary['circuits']), 'circuit groups.')


if __name__ == '__main__':
    main()
