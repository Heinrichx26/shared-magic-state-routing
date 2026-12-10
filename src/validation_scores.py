"""Certify a design selected on training data using bounded validation scores."""

import argparse
import json
from fractions import Fraction
from math import comb

import numpy as np

from decision_samples import alternatives, fitted
from latency_paths import ROOT


def lower_means(scores, training, validation, risk):
    count = int(validation.sum())
    minimum = scores.min(axis=1)
    span = np.ptp(scores, axis=1)
    unit = (scores - minimum[:, None]) / np.where(span[:, None] > 0, span[:, None], 1.)
    fitted_mean = unit @ training / training.sum()
    variance = (unit - fitted_mean[:, None])**2 @ training / training.sum()
    level = np.log(1 / risk)
    stake = np.minimum(.9, np.sqrt(2 * level / np.maximum(1, count * variance)))
    left = np.zeros(len(scores))
    right = np.ones(len(scores))
    for _ in range(40):
        middle = (left + right) / 2
        capital = np.log1p(stake[:, None] * (unit - middle[:, None])) @ validation
        reject = capital >= level
        left = np.where(reject, middle, left)
        right = np.where(reject, right, middle)
    return minimum + span * left


def check_coverage():
    checks = 0
    for size in (4, 12, 30):
        scores = np.array([[0., 1.], [-.3, .05], [2., 2.]])
        fitted = np.array([7, 3])
        lower = np.array([lower_means(scores, fitted, np.array([size-hits, hits]), .025)
                          for hits in range(size+1)])
        for probability in np.linspace(0., 1., 101):
            masses = np.array([comb(size, hits)*probability**hits*(1.-probability)**(size-hits)
                               for hits in range(size+1)])
            truth = scores @ [1-probability, probability]
            assert np.all(masses @ (lower > truth + 1.e-12) <= .025 + 1.e-12)
            checks += len(truth)
    return checks


def run(scale):
    base = ROOT / 'results/assessment'
    full = scale == 'full'
    if full:
        assert json.loads((base / 'smoke/validation_scores.json').read_bytes())['complete']
    designs, loads = alternatives()
    loads = np.asarray(loads)
    reference = json.loads((base / 'full/bank_validation.json').read_bytes())['enabled_factory_frontier'][5]['choices']
    truth = {tuple(item['sites']): float(Fraction(item['rates']['banks'])) for item in reference}
    coverage_checks = check_coverage()
    rows = []
    for count in ((1024, 2048, 4096, 8192, 16384) if full else (512, 4096)):
        for repeat in range(128 if full else 6):
            random = np.random.default_rng([82131479, int(full), count, repeat])
            train_left, train_right, test_left, test_right = random.multinomial(count, [1/8]*8, 4)
            _, sites, duals = fitted(designs, loads, train_left, train_right)
            left, right = (np.asarray(part) for part in zip(*duals, strict=True))
            hoeffding = ((left @ test_left + right @ test_right) / count -
                         (np.ptp(left, axis=1) + np.ptp(right, axis=1)) * np.sqrt(np.log(40)/(2 * count)))
            betting = lower_means(left, train_left, test_left, .025) + lower_means(right, train_right, test_right, .025)
            rows.append(dict(count=count, repeat=repeat, sites=list(sites), truth=truth[sites],
                             range_bound=max(0., float(np.min(hoeffding / loads))),
                             score_bound=max(0., float(np.min(betting / loads)))))
        print(count, [(key, sum(row[key] >= .2 for row in rows if row['count'] == count))
                      for key in ('range_bound', 'score_bound')], flush=True)
    (base / scale / 'validation_scores.json').write_text(json.dumps(dict(complete=True, binomial_checks=coverage_checks, rows=rows), indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scale', choices=('smoke', 'full'))
    run(parser.parse_args().scale)
