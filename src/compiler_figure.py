"""Plot the compiled-layout decision study from saved results only."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def draw():
    source = ROOT / 'results/full'
    decisions = json.loads((source / 'compiler_decisions.json').read_bytes())
    queues = json.loads((source / 'compiler_queues.json').read_bytes())
    dest = ROOT / 'article/figures'
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.linewidth': .6, 'axes.spines.top': False,
                         'axes.spines.right': False, 'xtick.major.width': .55, 'ytick.major.width': .55,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    teal, blue, grey, brown = '#12696c', '#40566f', '#9aa2a6', '#9c5b33'
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.5), layout='constrained', gridspec_kw={'wspace': .12})
    left.set_title('(a)  Site choice', loc='left', fontsize=9, fontweight='bold', pad=7)
    grid = np.linspace(0, 40, 801)
    styles = [('rate', 'Rate matching', grey, '-'), ('marginal', 'Single outputs', blue, '--'),
              ('product', 'Product law', brown, '-.'), ('bank', 'Bank records', teal, '-')]
    for key, label, color, style in styles:
        worst = np.array([record[key]['worst_time_increase_pct'] for record in decisions['records']])
        share = [100 * np.mean(worst > value + 1e-9) for value in grid]
        left.plot(grid, share, style, color=color, lw=1.4, label=label)
    left.set(xlim=(0, 40), ylim=(-3, 103), xlabel='Increase in worst-case batch time (%)', ylabel='Instances exceeding (%)')
    left.legend(loc='center left', bbox_to_anchor=(.02, .62), frameon=False, fontsize=7.3, handlelength=2.2, borderaxespad=.2)
    right.set_title('(b)  Queue replay', loc='left', fontsize=9, fontweight='bold', pad=7)
    predicted = np.array([case['predicted_growth'] for case in queues['cases']]) / 1000
    weak = [np.array(case['weak_backlog']) / 1000 for case in queues['cases']]
    strong = [np.array(case['strong_backlog']) / 1000 for case in queues['cases']]
    line = np.array([0, 8.2])
    right.plot(line, line, ':', color=grey, lw=.9, zorder=0)
    for values, color, marker, face, label in [(weak, brown, 'o', brown, 'Product-law choice'), (strong, teal, 's', 'white', 'Bank-record choice')]:
        medians = np.array([np.median(value) for value in values])
        spread = np.array([[median - value.min(), value.max() - median] for median, value in zip(medians, values)]).T
        right.errorbar(predicted, medians, yerr=spread, fmt=marker, ms=3.8, lw=.9, capsize=1.6, color=color,
                       markerfacecolor=face, label=label)
    right.set(xlim=(3.8, 8.0), ylim=(-.4, 8.2), xlabel=r'Predicted backlog ($10^3$ requests)', ylabel=r'Final backlog ($10^3$ requests)')
    right.legend(loc='upper left', frameon=False, fontsize=7.3, handlelength=1.4, borderaxespad=.2)
    for suffix in ('pdf', 'svg'):
        fig.savefig(dest / ('compiler_decisions.' + suffix), metadata={'Creator': 'Matplotlib'}, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


if __name__ == '__main__':
    draw()
