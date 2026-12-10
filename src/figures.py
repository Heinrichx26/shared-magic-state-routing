import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from summarize import ROOT, read_results, summarize


INK = '#223549'
MUTED = '#647687'
BLUE = '#196280'
ORANGE = '#A75023'
GREEN = '#327665'
PURPLE = '#6B4C9A'
GRID = '#E7EDF1'
WIDTH = 6.02

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.2, 'axes.labelsize': 8.2,
                     'axes.titlesize': 8.7, 'axes.titleweight': 'medium', 'axes.edgecolor': MUTED,
                     'axes.linewidth': .55, 'axes.spines.top': False, 'axes.spines.right': False,
                     'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': .55,
                     'ytick.major.width': .55, 'legend.fontsize': 7.2, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none', 'lines.linewidth': 1.3,
                     'lines.markersize': 4.2, 'savefig.facecolor': 'white'})


def axis_style(axis, label, title, grid='y'):
    axis.set_title(f'({label})  {title}', loc='left', pad=8)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.60)


def save(figure, destination, name):
    figure.savefig(destination / f'{name}.pdf', metadata={'Title': name.replace('_', ' ').capitalize()})
    figure.savefig(destination / f'{name}.svg')
    plt.close(figure)


def lines(axis, x, y, label, color, style, marker):
    axis.plot(x, y, color=color, linestyle=style, marker=marker, label=label,
              markeredgewidth=1., markeredgecolor=color, markerfacecolor='white')


def capacity_figure(data, destination, dependence=None):
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.75))
    figure.subplots_adjust(left=.108, right=.979, bottom=.395, top=.86, wspace=.34)
    axis_style(left, 'a', 'Channel width')
    exact = [row for row in data['capacity'] if row['right_weight'] == 3]
    for common, label, color, style, marker in ((0., 'Independent outputs', BLUE, '-', 'o'),
                                                 (.75, '75% shared frames', ORANGE, '--', 's')):
        subset = [row for row in exact if row['common'] == common]
        lines(left, [row['width'] for row in subset], [row['throughput'] for row in subset], label, color, style, marker)
    if dependence is not None:
        guaranteed = sorted((row for row in dependence['sensitivity'] if row['law'] == 'equal'),
                            key=lambda row: row['width'])
        independent_throughput = [next(row['throughput'] for row in exact
                                        if row['common'] == 0. and row['width'] == width)
                                  for width in [row['width'] for row in guaranteed]]
        lower_throughput = [row['guaranteed_throughput'] for row in guaranteed]
        left.fill_between([row['width'] for row in guaranteed], lower_throughput,
                          independent_throughput, color=BLUE, alpha=.10, linewidth=0)
        left.plot([row['width'] for row in guaranteed],
                  [row['guaranteed_throughput'] for row in guaranteed],
                  color=PURPLE, linestyle='-.', marker='D', label='Marginal-only guarantee',
                  markerfacecolor='white', markeredgewidth=1.)
    left.set(xlabel='Crossing tiles', ylabel='Capacity (states per epoch)', xticks=range(5), ylim=(1.0, 4.25))
    handles, labels = left.get_legend_handles_labels()
    handles.append(Patch(facecolor=BLUE, alpha=.10, edgecolor='none'))
    labels.append('Independent-dependence gain')
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.29, .055), ncol=2,
                  handlelength=1.5, columnspacing=1.2, borderaxespad=0., fontsize=6.8)

    axis_style(right, 'b', 'Fixed routing footprint')
    for placement, label, color, style, marker in (('edge', 'Edge sites', BLUE, '-', 'o'),
                                                    ('adjacent_open', 'Interior; crossings open', GREEN, ':', '^'),
                                                    ('crossing', 'Crossing sites occupied', ORANGE, '--', 's')):
        subset = [row for row in data['floorplans'] if row['placement'] == placement]
        lines(right, [row['added'] for row in subset], [row['throughput'] for row in subset], label, color, style, marker)
    right.set(xlabel='Added factories', ylabel='Capacity (states per epoch)', xticks=range(4), ylim=(3.0, 5.35))
    handles, labels = right.get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.755, .028), ncol=1,
                  handlelength=1.5, labelspacing=.18, borderaxespad=0., fontsize=6.8)
    save(figure, destination, 'capacity')


def errorbar(axis, x, indexed, label, color, style, marker):
    mean = np.array([item['mean'] for item in indexed])
    error = (mean - [item['lower'] for item in indexed], [item['upper'] for item in indexed] - mean)
    axis.errorbar(x, mean, yerr=error, color=color, marker=marker, linestyle=style, capsize=2.1,
                  elinewidth=.8, label=label, markerfacecolor='white', markeredgewidth=1.)


def dispatch_figure(summary, destination):
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.78))
    figure.subplots_adjust(left=.110, right=.984, bottom=.242, top=.885, wspace=.73)
    axis_style(left, 'a', 'Queue growth')
    left.axvline(1., color=MUTED, linewidth=.8, linestyle=':')
    left.axhline(0., color=MUTED, linewidth=.55)
    for policy, name, color, style, marker in (('queue_weight', 'Queue weights', BLUE, '-', 'o'),
                                                ('greedy', 'Greedy paths', ORANGE, '--', 's')):
        selected = sorted((row for row in summary['queues'] if row['name'].startswith('load_') and row['policy'] == policy),
                          key=lambda row: row['load'])
        errorbar(left, [row['load'] for row in selected], [row['backlog_growth'] for row in selected], name, color, style, marker)
    left.set(xlabel='Arrival rate / exact capacity', ylabel='Queue growth (requests per epoch)',
             xlim=(.69, 1.31), ylim=(-.045, .85), xticks=[.75, 1., 1.25])
    left.legend(loc='upper left', handlelength=1.5, borderaxespad=.35)

    axis_style(right, 'b', 'Circuit makespan', grid='x')
    right.axvline(0., color=MUTED, linewidth=.75, linestyle=':')
    right.set_yticks(range(7), ['Generated', 'Public', 'Wider channel', 'Intermittent closure',
                               'With storage', 'Two stages', 'Low yield'], fontsize=7.0)
    right.tick_params(axis='y', length=0., pad=3.)
    scenario_order = ['generated', 'public', 'public_wide', 'public_blocked', 'public_buffered', 'public_two_stage', 'public_rare']
    lookup = {(row['name'], row['policy']): row for row in summary['circuits']}
    for policy, label, marker, color, shift in (('critical_path', 'Remaining work', 'o', BLUE, .12),
                                                ('queue_weight', 'Queue weights', 's', ORANGE, -.12)):
        estimates = [lookup[(scenario, policy)]['relative_makespan_percent'] for scenario in scenario_order]
        mean = np.array([item['mean'] for item in estimates])
        error = (mean - [item['lower'] for item in estimates], [item['upper'] for item in estimates] - mean)
        right.errorbar(mean, np.arange(len(mean)) + shift, xerr=error, color=color, linestyle='none', marker=marker,
                       capsize=2.1, elinewidth=.8, markerfacecolor='white', markeredgewidth=1., label=label)
    right.set(xlabel='Change from oldest first (%)', xlim=(-19., 11.), xticks=[-15, -10, -5, 0, 5, 10], ylim=(6.55, -.6))
    right.legend(ncol=2, loc='lower center', bbox_to_anchor=(.806, .022), bbox_transform=figure.transFigure,
                 handlelength=.9, columnspacing=.9, borderaxespad=0.)
    save(figure, destination, 'dispatch')


def sensitivity_figure(data, destination):
    figure, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.88))
    figure.subplots_adjust(left=.113, right=.98, bottom=.33, top=.89, wspace=.38)
    axis_style(left, 'a', 'Sampled capacity')
    selected = [row for row in data['estimated_capacity'] if row['samples'] == 30000]
    overview = {scale: [row for row in selected if row['programs'] == scale] for scale in (8, 16, 32, 64)}
    chosen = [min(overview[scale], key=lambda row: row['seed']) for scale in overview]
    for index, row in enumerate(chosen):
        low, high, cap = row['lower'], row['upper'], row['combined_upper']
        left.plot([index, index], [low, high], color='#BDC7CF', linewidth=3.5, solid_capstyle='round',
                  label='Samples only' if index == 0 else None)
        left.plot([index, index], [low, cap], color=BLUE, linewidth=3.5, solid_capstyle='round',
                  label='With geometric bound' if index == 0 else None)
    left.scatter([0], [23 / 96], color=INK, marker='D', s=14., zorder=3, label='Exact small case')
    left.set(xlabel='Program ports', ylabel='Capacity along the demand vector',
             xticks=range(4), xticklabels=tuple(overview), xlim=(-.4, 3.4), ylim=(.16, .255))
    left.legend(loc='lower center', bbox_to_anchor=(.293, .025), bbox_transform=figure.transFigure,
                handlelength=1.3, borderaxespad=0.)

    axis_style(right, 'b', 'Reserve for 99% service')
    for supply, crossing, name, color, style, marker in (('independent', 'unlimited', 'Independent, open', BLUE, '-', 'o'),
                                                          ('independent', 'separate', 'Independent, separate', GREEN, ':', '^'),
                                                          ('common_rate', 'unlimited', 'Common yield, open', ORANGE, '--', 's')):
        rows = [row for row in data['reserves'] if (row['supply'], row['crossing_kind'], row['service']) == (supply, crossing, .99)]
        lines(right, [row['programs'] for row in rows], [row['reserve_total'] for row in rows], name, color, style, marker)
    right.set(xscale='log', yscale='log', xlabel='Programs', ylabel='Reserved states')
    right.set_xticks([4, 32, 256, 2048, 8192], ['4', '32', '256', '2,048', '8,192'], fontsize=7.2)
    right.legend(loc='lower center', bbox_to_anchor=(.796, .025), bbox_transform=figure.transFigure,
                 handlelength=1.6, borderaxespad=0.)
    save(figure, destination, 'sensitivity')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT / 'results' / 'full')
    parser.add_argument('--output', type=Path, default=ROOT / 'article' / 'figures')
    options = parser.parse_args()
    data = read_results(options.results)
    options.output.mkdir(exist_ok=True, parents=True)
    dependence_path = options.results / 'dependence.json'
    dependence = json.loads(dependence_path.read_text(encoding='utf-8')) if dependence_path.exists() else None
    capacity_figure(data, options.output, dependence)
    dispatch_figure(summarize(data), options.output)
    sensitivity_figure(data, options.output)


if __name__ == '__main__':
    main()
