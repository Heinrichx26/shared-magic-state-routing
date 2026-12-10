"""Stress-test queue selection under stationary Markov-modulated supply."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np
from decision_queues import queue_trajectory
from telemetry_study import costs_for, instance


ROOT = Path(__file__).resolve().parents[1]


def markov_supply(frames, masses, persistence, seed):
    random = np.random.default_rng(np.random.SeedSequence([seed, 1937]))
    refresh = random.random(frames) >= persistence
    refresh[0] = True
    draws = np.searchsorted(np.cumsum(masses), random.integers(int(masses.sum()), size=frames), side='right')
    return draws[np.maximum.accumulate(np.where(refresh, np.arange(frames), 0))]


def run(scale):
    full = scale == 'full'
    output_dir = ROOT / 'results' / 'assessment' / scale
    if full:
        smoke = json.loads((output_dir.parent / 'smoke' / 'markov_stress.json').read_bytes())
        assert smoke['complete']

    queue_data = json.loads((ROOT / 'results/assessment/full/decision_queues.json').read_bytes())
    fabric, split, demand = instance('two1')
    costs, patterns = costs_for(fabric, split)
    raw_ranks = costs.reshape((len(costs), -1))
    selected = {'certified': [0, 1, 2, 4, 5], 'product_tie': [0, 1, 3, 4, 5]}
    index = {tuple(bits): count for count, bits in enumerate(patterns)}
    clipped = {}
    for label, sites in selected.items():
        active = np.asarray([int(site in sites) for site in range(6)])
        retained = [index[tuple(bits * active)] for bits in patterns]
        clipped[label] = np.ascontiguousarray(raw_ranks[:, retained])

    weights = {law: np.asarray(masses, dtype=np.int64) for law, masses in queue_data['coupling_weights'].items()}
    expected_rates = {}
    right = np.asarray(queue_data['cut_ports'])
    cut_mask = sum(1 << int(port) for port in right)
    group_weights = [sum(value for port, value in enumerate(demand) if mask >> port & 1) for mask in range(1, 64)]
    frames = 65536 if full else 4096
    seeds = range(24) if full else range(2)
    persistences = (0.0, 0.9, 0.99) if full else (0.0, 0.9)
    checkpoints = np.asarray([frames // 4, frames // 2, frames], dtype=np.int64)
    rows = []

    for law, masses in weights.items():
        assert masses.shape == (64,) and np.all(masses >= 0)
        joint = masses.reshape(8, 8)
        assert np.all(joint.sum(axis=0) * 8 == masses.sum()) and np.all(joint.sum(axis=1) * 8 == masses.sum())
        expected_rates[law] = {label: str(min(Fraction(int(mean), int(masses.sum()) * target)
                                                 for mean, target in zip(matrix[1:] @ masses, group_weights)))
                               for label, matrix in clipped.items()}
        assert expected_rates[law] == queue_data['exact_rates'][law]

        for persistence in persistences:
            for seed in seeds:
                supply = markov_supply(frames, masses, persistence, 801283 + seed)
                arrivals = (np.random.default_rng(801283 + seed).random((frames, 6)) < np.asarray(demand) / 5).astype(np.int64)
                for label, matrix in clipped.items():
                    history = queue_trajectory(matrix, arrivals, supply, checkpoints)
                    rate = expected_rates[law][label]
                    cut_balance = np.cumsum(arrivals[:,right].sum(axis=1) - matrix[cut_mask, supply])[checkpoints-1]
                    assert np.all(history[:,right].sum(axis=1) >= np.maximum(cut_balance, 0))
                    rows.append(dict(law=law, persistence=persistence, seed=801283 + seed,
                                     layout=label, frames=frames, capacity_factor=rate,
                                     right_port_net_input=cut_balance.tolist(),
                                     backlog=[int(values.sum()) for values in history],
                                     offered=[int(arrivals[:stop].sum()) for stop in checkpoints]))

    groups = []
    for law in weights:
        for persistence in persistences:
            endpoints = {}
            for label in selected:
                subset = [row for row in rows if row['law'] == law and row['persistence'] == persistence and row['layout'] == label]
                values = [row['backlog'][-1] for row in subset]
                endpoints[label] = values
                groups.append(dict(law=law, persistence=persistence, layout=label,
                                   exact_capacity_factor=expected_rates[law][label],
                                   endpoint_backlog_median=median(values),
                                   endpoint_backlog_q25=float(np.quantile(values, .25)),
                                   endpoint_backlog_q75=float(np.quantile(values, .75)),
                                   endpoint_backlog_max=max(values), runs=len(values)))
            differences = np.asarray(endpoints['product_tie']) - np.asarray(endpoints['certified'])
            random = np.random.default_rng(2001 + int(100 * persistence) + (0 if law == 'independent' else 500))
            bootstrap = np.median(random.choice(differences, size=(20000, len(differences)), replace=True), axis=1)
            groups.append(dict(law=law, persistence=persistence, contrast='product_tie minus certified',
                               paired_endpoint_backlog_difference_median=float(np.median(differences)),
                               paired_bootstrap_95_interval=[float(np.quantile(bootstrap, .025)),
                                                             float(np.quantile(bootstrap, .975))],
                               positive_pairs=int(np.count_nonzero(differences > 0)), runs=len(differences)))

    result = dict(complete=True, description='Finite-state stationary Markov supply with unchanged one-epoch bank histograms',
                  frames=frames, persistence=persistences, checkpoints=checkpoints.tolist(), right_ports=right.tolist(),
                  stationary_bank_pattern_probabilities=[[1 / 8] * 8, [1 / 8] * 8],
                  exact_capacity_factors=expected_rates, groups=groups, rows=rows)
    (output_dir / 'markov_stress.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    for row in groups:
        print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scale', choices=['smoke', 'full'])
    run(parser.parse_args().scale)
