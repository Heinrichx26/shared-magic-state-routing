"""Create editable figures from archived values without running network experiments."""

import json
from math import ceil, sqrt
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'article' / 'figures'
BLUE, AMBER, GREEN, INK = '#16598B', '#B3481E', '#007565', '#1B3045'
RULE, GRID = '#657B8B', '#D7E1E7'
mpl.rcParams.update({'svg.fonttype':'none', 'pdf.fonttype':42, 'font.size':8.3,
                     'font.family':'DejaVu Sans', 'mathtext.fontset':'stix', 'text.color':INK,
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.labelsize':8.6,
                     'axes.labelcolor':INK, 'axes.linewidth':.65, 'axes.edgecolor':RULE,
                     'xtick.color':INK, 'ytick.color':INK, 'xtick.labelsize':7.7, 'ytick.labelsize':7.7,
                     'xtick.major.size':2.4, 'ytick.major.size':2.4, 'xtick.major.width':.65,
                     'ytick.major.width':.65, 'lines.dash_capstyle':'round', 'lines.solid_capstyle':'round'})


def records(name):
    return json.loads((ROOT / 'results' / (name+'_full.json')).read_bytes())


def store(chart, label):
    for ext in ['pdf', 'svg']:
        chart.savefig(TARGET / f'{label}.{ext}',bbox_inches='tight',pad_inches=.035)
    plt.close(chart)


def scaling():
    capacities = [row for row in records('scaling')['records'] if row['probability'] == .5 and row['width'] >= 8]
    risks = [row for row in records('erasure')['records'] if row['prob'] == .5 and row['slots'] == row['width']]
    blocks = [row for row in records('persistence')['records'] if row['erasure'] == 0 and 2 * row['slots'] == row['width']]
    chart, axes = plt.subplots(1, 3, figsize=(6.5, 2.12), sharey=True, gridspec_kw={'width_ratios':[8,7,6]})
    chart.subplots_adjust(left=.078, bottom=.203, right=.942, wspace=.43, top=.86)
    panels = [('(a)  Capacity', [8,32,128,512,2048], [r'$B=0$', r'$B=\lceil\sqrt{n}\rceil$', r'$B=n$']),
              ('(b)  Erasure', [8,32,128,1024], [r'$\epsilon=25\%$', r'$\epsilon=1\%$', r'$\epsilon=1/n$']),
              ('(c)  Persistence', [8,32,128,512], [r'$r=10$', r'$r=4$', r'$r=1$'])]
    styles = [(AMBER,'s',(0,(3.8,2.1))), (BLUE,'^',(0,(1,1.9))), (GREEN,'o','-')]
    for panel, (axis, (title, ticks, labels)) in enumerate(zip(axes, panels)):
        axis.set_xscale('log', base=2)
        axis.set_yscale('log', base=2)
        axis.set_ylim(.41, 25)
        axis.set_xlim(7, ticks[-1] * 1.11)
        axis.set_xticks(ticks, ticks)
        axis.set_yticks([.5,1,2,4,8,16], ['0.5','1','2','4','8','16'])
        axis.set_title(title, loc='left', size=8.7, weight='semibold', pad=5)
        axis.set_axisbelow(True)
        axis.grid(axis='y', lw=.48, color=GRID)
        axis.tick_params(pad=2.1)
        if panel:
            axis.tick_params(axis='y', length=0)
            axis.spines['left'].set_visible(False)
        else:
            axis.set_ylabel('Missed deliveries per slot', labelpad=3)
        for index, (color, marker, line) in enumerate(styles):
            if panel == 0:
                data = [row for row in capacities if row['slots'] == (0, ceil(sqrt(row['width'])), row['width'])[index]]
            elif panel == 1:
                data = [row for row in risks if row['failure'] == (.25, .01, 1 / row['width'])[index]]
            else:
                data = [row for row in blocks if row['repeat'] == (.9, .75, 0.)[index]]
            widths, losses = zip(*sorted((row['width'], row['loss']) for row in data))
            assert widths == tuple(2 ** power for power in range(3, ticks[-1].bit_length()))
            markers = list(range(len(widths)))
            if panel == 1 and index in (1, 2):
                markers = sorted(set(range(index - 1, len(widths), 2)) | {len(widths) - 1})
            if panel == 2 and index == 0:
                markers = markers[1:]
            axis.plot(widths, losses, color=color, ls=line, marker=marker, markersize=3.8, markevery=markers,
                      markerfacecolor=color if index == 2 else 'white', markeredgewidth=.9, lw=1.32, clip_on=False)
            axis.annotate(labels[index], (widths[-1],losses[-1]), xytext=(4,0), textcoords='offset points',
                          ha='left', va='center', size=9.1, color=color, annotation_clip=False)
    chart.supxlabel('Number of ports, $n$', fontsize=8.6, y=.008)
    store(chart, 'capacity')


def runtime():
    data = records('allocation')
    rows = [row for row in data['aggregate'] if row['group'] == 'arithmetic']
    assert [(row['model'],row['failure']) for row in rows] == [(model, risk) for model in range(3) for risk in (0.,.05)]
    chart, axis = plt.subplots(figsize=(3.19, 1.95))
    chart.subplots_adjust(left=.37, right=.956, bottom=.23, top=.866)
    positions = np.array([0., 1., 2.45, 3.45, 4.9, 5.9])
    axis.set_xlim(0, 20.5)
    axis.set_ylim(6.57, -.68)
    axis.set_xticks([0,5,10,15,20])
    axis.set_yticks([])
    axis.set_xlabel('Time saved (%)', labelpad=3)
    axis.tick_params(pad=2)
    axis.spines['left'].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis='x', color=GRID, lw=.48)
    for label, middle in zip(('Independent','Complementary','Persistent'),positions.reshape(3,2).mean(axis=1)):
        axis.annotate(label, (0,middle), xytext=(-20,0), textcoords='offset points', ha='right', va='center', fontsize=7.9)
    for position, row in zip(positions, rows):
        axis.annotate(f"{row['failure']:.0%}", (0,position), xytext=(-4.5,0), textcoords='offset points',
                      ha='right', va='center', fontsize=7.6, color='#3D5261')
        axis.hlines(position, row['reduction'][data['metrics'].index('states')],
                    row['reduction'][data['metrics'].index('fixed_pairs')], color='#ADBEC8', lw=.82, zorder=1)
    for boundary in (1.725,4.175):
        axis.axhline(boundary,xmin=-.61,xmax=1, color=GRID, lw=.55,clip_on=False)
    for policy, marker, color, label, anchor in [('states','o',BLUE,'States',2.7), ('fixed_split','D',GREEN,'Split',10.55),
                                                ('fixed_pairs','s',AMBER,'Fixed pairs',17.55)]:
        index = data['metrics'].index(policy)
        means = np.array([row['reduction'][index] for row in rows])
        intervals = np.array([row['interval'][index] for row in rows])
        bounds = np.stack([means-intervals[:,0], intervals[:,1]-means])
        assert np.all(bounds >= 0)
        axis.errorbar(means, positions, xerr=bounds, color=color, fmt=marker, markersize=3.65, capsize=2.3,
                      lw=1.05, capthick=.78, markeredgewidth=.8, mfc='white' if policy == 'fixed_split' else color, zorder=3)
        axis.text(anchor,1.04,label,ha='center',va='bottom',transform=axis.get_xaxis_transform(),
                  size=7.65,weight='semibold',color=color)
    store(chart,'times')


def reserve():
    entries = [row for row in records('design')['curves'] if row['ports'] == 8 and row['risk'] == 0]
    chart, axes = plt.subplots(1, 3, figsize=(6.53,2.02), gridspec_kw={'width_ratios':[1.16,1,.85]})
    chart.subplots_adjust(left=.08, right=.983, bottom=.215, top=.86, wspace=.55)
    for axis, title in zip(axes, ['(a)  Injection loss','(b)  Feasible links','(c)  Gate saving']):
        axis.set_title(title, loc='left', size=8.7, weight='semibold', pad=6)
        axis.tick_params(pad=2)
        axis.set_axisbelow(True)
        axis.grid(axis='y', lw=.45, color=GRID)
    loss, count, delay = axes
    loss.set(xlim=(-.15,9.9), ylim=(.45,1.15), xticks=[0,2,4,6,8], yticks=[.5,.7,.9,1.1],
             xlabel='Central positions', ylabel='Misses per slot')
    loss.axhline(.8, ls=(0,(2,2)), lw=.8, color=RULE)
    colors = (GREEN, BLUE, AMBER)
    for index, (row, color, marker) in enumerate(zip(entries, colors, ['o','s','^'])):
        duration = round(1/(1-row['repeat']))
        values = np.asarray(row['loss'])
        loss.plot(np.arange(9), values, marker=marker, markersize=3.1, color=color, lw=1.16,
                  markeredgewidth=.8, mfc='white' if index else color, markevery=[0,2,4,6,8])
        loss.text(8.42, values[-1], f'$r{{=}}{duration}$', color=color, va='center', fontsize=8.4)
        exact = values[::-2]
        count.step(np.r_[exact,1.13], [0,1,2,3,4,4], where='post', color=color, lw=1.25,
                   ls=['-',(0,(4,1.5)),(0,(1,1.7))][index])
        count.plot(exact[0],0,marker=marker,markersize=3.5,color=color,mfc='white',zorder=4)
        limit = np.sum(.8 >= exact)-1
        count.plot(.8, limit, marker=marker if limit >= 0 else 'x', markersize=4.5, color=color, zorder=5)
    count.axvline(.8, lw=.7, ls=(0,(2,2)), color=RULE, zorder=0)
    count.set(xlim=(.48,1.13), ylim=(-1.34,4.35), xticks=[.5,.8,1.1], xlabel='Allowed misses',
              ylabel='Equipped spokes', yticks=[-1,0,1,2,3,4], yticklabels=['','0','1','2','3','4'])
    count.text(.845,-1,'Infeasible',color=AMBER,fontsize=7.1,va='center')
    count.tick_params(axis='y', labelsize=7.1)
    delay.set(xlim=(.52,4.48), ylim=(0,3.55), xticks=[1,2,3,4], yticks=[0,.8,1.6,2.4,3.2],
              yticklabels=['0','0.8','1.6','2.4','3.2'], xlabel='Mean length, $r$', ylabel='Slots saved')
    delay.plot([1,4],[.8,3.2], color=RULE, lw=1.2)
    for duration, color, marker in zip([1,2,4], colors, ['o','s','^']):
        delay.plot(duration, .8*duration, color=color, marker=marker, markersize=4.5)
    store(chart,'reserve')


def calibration():
    data = records('calibration')['summary']
    chart, axis = plt.subplots(figsize=(3.16,1.96))
    chart.subplots_adjust(left=.32, bottom=.22, right=.97, top=.85)
    axis.set(xlim=(-2.5,22.5), ylim=(-.55,5.95), xticks=[0,5,10,15,20], yticks=[], xlabel='Time saved (%)')
    axis.spines['left'].set_visible(False)
    axis.tick_params(pad=2)
    axis.set_axisbelow(True)
    axis.grid(axis='x', color=GRID, lw=.5)
    axis.axvline(0, color=RULE, lw=.7)
    axis.axhline(2.7, xmin=-.44, xmax=1, lw=.6, color=GRID, clip_on=False)
    for block, (record, name) in enumerate(zip(data,['8 ports','32 ports'])):
        for offset, (label, color, marker) in enumerate(zip(['Equal','Estimated','Known'], [RULE,BLUE,GREEN], ['^','o','s'])):
            level = 5.4 - block*3.4 - offset
            point = record['mean'][offset]
            left, right = record['interval'][offset]
            axis.errorbar(point,level,xerr=[[point-left],[right-point]],color=color,fmt=marker,markersize=3.9,
                          lw=1.1, capsize=2.35,capthick=.75,mfc='white' if not offset else color)
            axis.annotate(label,(-2.5,level),xytext=(-3,0),textcoords='offset points',va='center',ha='right',size=7.6,color=color)
        axis.annotate(name,(-2.5,4.4-block*3.4),xytext=(-47,0),textcoords='offset points',rotation=90,
                      size=7.6, weight='bold', va='center', ha='center')
    store(chart,'calibration')


def portfolio():
    rows = records('validation')['records']
    names = list(dict.fromkeys(row['name'] for row in rows))
    labels = [name.split('_')[0].capitalize()+' '+name.split('_n')[1] for name in names]
    centers = np.arange(len(names), dtype=float)
    chart, axis = plt.subplots(figsize=(3.22,2.32))
    chart.subplots_adjust(left=.297,bottom=.222,right=.96,top=.846)
    axis.set(xlim=(-5,15), ylim=(5.58,-.61),xticks=[-5,0,5,10,15],yticks=centers,yticklabels=labels,xlabel='Time saved (%)')
    axis.spines['left'].set_visible(False)
    axis.tick_params(axis='y',length=0,pad=4)
    axis.tick_params(axis='x',pad=2)
    axis.set_axisbelow(True)
    axis.grid(axis='x',color=GRID,lw=.45)
    axis.axvline(0,color=RULE,lw=.75)
    axis.axhline(3.5, xmin=-.42,xmax=1,color=GRID,lw=.6,clip_on=False)
    for ports,color,offset,marker in [(8,BLUE,-.145,'o'),(16,AMBER,.145,'s')]:
        values = []
        for name in names:
            subset = [row['times'] for row in rows if row['ports']==ports and row['name']==name]
            assert len(subset)==8
            values.append(np.mean([100*(1-np.mean(item['critical'])/np.mean(item['portfolio'])) for item in subset]))
        axis.hlines(centers+offset, np.zeros(len(values)),values,color=color,lw=1.15)
        axis.scatter(values,centers+offset,marker=marker,s=15,edgecolors=color,facecolors='white' if ports==8 else color,
                     lw=.95,zorder=3,label=f'{ports} ports')
    axis.legend(loc='lower center', bbox_to_anchor=(.48,1.012),ncol=2,frameon=False,handletextpad=.25,
                borderaxespad=0.,columnspacing=1.,fontsize=7.6)
    store(chart,'portfolio')


if __name__ == '__main__':
    TARGET.mkdir(exist_ok=True,parents=True)
    scaling()
    runtime()
    reserve()
    calibration()
    portfolio()
