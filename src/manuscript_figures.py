"""Draw the manuscript figures from the saved queue and schedule records."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'results/assessment/full'
DESTINATION = ROOT / 'article/figures'
TEAL, INK, RUST, GREY = '#08746B', '#34475B', '#8C4A29', '#B6C1C8'


def save(figure, stem):
    for extension in ('pdf','svg'):
        figure.savefig(DESTINATION / (stem + '.' + extension), bbox_inches='tight', pad_inches=.04)
    plt.close(figure)


def design(summary):
    figure, (budget, queue, streak) = plt.subplots(1, 3, figsize=(7.15,2.47), layout='constrained', gridspec_kw={'wspace':.09})
    frontier = summary['model']['frontier']
    counts = np.arange(2,7)
    budget.set_title('(a)  Factory budget',loc='left')
    for key, label, shade, marker, style in [('marginals','Single outputs',INK,'s','--'),('banks','Bank records',TEAL,'o','-')]:
        values = [float(Fraction(frontier[index][key])) for index in counts]
        budget.plot(counts, values, style, color=shade, marker=marker, markersize=4 if key=='banks' else 6,
                    markerfacecolor='white', label=label)
    budget.axhline(.20,color=RUST,linewidth=.85,linestyle=':')
    budget.text(2.02,.197,'Target 0.20',fontsize=8,color=RUST,va='top')
    budget.set(xlabel='Enabled factories',ylabel='Guaranteed load factor',xticks=counts,
               yticks=[.08,.12,.16,.20,.24],ylim=(.073,.242),xlim=(1.84,6.15))
    budget.legend(loc='lower right')
    records = json.loads((RECORDS/'decision_queues.json').read_bytes())
    queue.set_title('(b)  Redrawn supply',loc='left')
    for key, label, shade, marker in [('product_tie','Layout B',INK,'s'),('certified','Layout A',TEAL,'o')]:
        values = [[sum(vector) for vector in row['configurations'][key]['backlogs']]
                  for row in records['rows'] if row['law']=='bottleneck']
        queue.plot(records['checkpoints'],np.median(values,axis=0),marker=marker,color=shade,markerfacecolor='white',label=label)
    queue.set(xscale='log',yscale='log',xlabel='Logical epochs',ylabel='Median pending requests',
              xticks=records['checkpoints'],xticklabels=['4,096','16,384','65,536'],yticks=[10,100,1000],ylim=(5.8,7000))
    queue.minorticks_off()
    queue.legend(loc='upper left',handlelength=1.2)
    stress = json.loads((RECORDS/'markov_stress.json').read_bytes())['groups']
    for key, shade, marker, shift in [('certified',TEAL,'o',-.08),('product_tie',INK,'s',.08)]:
        rows = [row for row in stress if row['law']=='bottleneck' and row.get('layout')==key]
        centers = np.array([row['endpoint_backlog_median'] for row in rows])
        limits = np.array([[row['endpoint_backlog_q25'],row['endpoint_backlog_q75']] for row in rows]).T
        streak.errorbar(np.arange(3)+shift,centers,yerr=[centers-limits[0],limits[1]-centers],fmt=marker,
                        color=shade,mfc='white',capsize=3,elinewidth=1.25,markersize=5)
    streak.set_title('(c)  Persistent supply',loc='left')
    streak.set(yscale='log',xlabel=r'Repeat probability $\rho$',ylabel='Endpoint backlog',xlim=(-.4,2.4),ylim=(3,12000),
               xticks=[0,1,2],xticklabels=['0','0.90','0.99'],yticks=[10,100,1000,10000])
    streak.minorticks_off()
    save(figure,'design_decision')


def recording():
    data = json.loads((RECORDS/'frozen_replay.json').read_bytes())
    totals = {key:float(Fraction(count)) for key,count in data['totals'].items()}
    figure, (share,effect) = plt.subplots(1,2,figsize=(6.6,2.18),layout='constrained',gridspec_kw={'wspace':.1})
    names = ['Single outputs', 'Shortest pairs', 'Calibrated pairs']
    for pos, (key, tone) in enumerate([('individual',INK),('nearest',INK),('selected',TEAL)]):
        value = 100*totals[key]/totals['synchronized']
        share.hlines(pos,82,value,lw=2,color=GREY)
        share.scatter(value,pos,marker='o' if key=='selected' else 's',s=24,color=tone,zorder=3)
        share.annotate(f'{value:.1f}',(value,pos),xytext=(4,0),textcoords='offset points',va='center',color=tone,fontsize=8)
    share.set(yticks=range(3),yticklabels=names,xlim=(82,100.6),ylim=(-.6,2.65),xticks=[85,90,95,100],xlabel='Share of full records (%)')
    share.axvline(100,color=GREY,ls=':',lw=1)
    share.set_title('(a)  Service at two ports',loc='left')
    effect.set_title('(b)  Effect of distance budget',loc='left')
    pairs = [('cap_nearest','nearest'),('cap_listed','listed'),('selected','nearest')]
    for pos,(key,reference) in enumerate(pairs):
        value = 100*(totals[key]/totals[reference]-1)
        lower,upper = 100*(np.asarray(data['bootstrap_ratio_95'][key+'/'+reference])-1)
        effect.errorbar(value,pos,xerr=[[value-lower],[upper-value]],fmt='o',mfc='white',color=TEAL,elinewidth=1.6,capsize=3)
    effect.axvline(0,color=GREY,linestyle=':',lw=1)
    effect.set(yticks=range(3),yticklabels=['Shortest / shortest','List budget / list','Free / shortest'],ylim=share.get_ylim(),
               xlim=(-.25,3.05),xticks=[0,1,2,3],xlabel='Gain over comparator (%)')
    for axis in (share,effect):
        axis.spines['left'].set_visible(False)
        axis.tick_params(axis='y',length=0)
    save(figure,'recording_decision')


def traces(summary):
    figure, axis = plt.subplots(figsize=(5.45,1.75),layout='constrained')
    for index, (key, label) in enumerate([('public_arithmetic','Arithmetic circuits'),('puremagic','Scheduler test circuits')]):
        marginal, bank, synchronized = summary['traces']['groups'][key]['port_counts']
        left, right = 100*marginal/synchronized, 100*bank/synchronized
        axis.plot([left,right],[index,index],color=GREY,linewidth=2.5)
        axis.scatter(left,index,color=INK,marker='s',s=25,zorder=3)
        axis.scatter(right,index,color=TEAL,marker='o',s=32,zorder=3)
        for value,shade in [(left,INK),(right,TEAL)]:
            axis.annotate(f'{value:.1f}',(value,index),xytext=(0,6),textcoords='offset points',ha='center',color=shade,fontsize=8)
    axis.axvline(100,color=GREY,linewidth=1,linestyle=':')
    axis.set(yticks=[0,1],yticklabels=['Arithmetic circuits','Scheduler test circuits'],xticks=[80,85,90,95,100],
             xlim=(78.,101.),ylim=(-.45,1.58),xlabel='Share of synchronized service (%)')
    axis.spines['left'].set_visible(False)
    axis.tick_params(axis='y',length=0,pad=6)
    save(figure,'trace_service')


def evidence():
    figure, (landscape, windows, samples) = plt.subplots(1, 3, figsize=(6.05,2.3), layout='constrained',
                                                         gridspec_kw={'width_ratios':[1.05,1.0,1.05]})
    rows = json.loads((RECORDS/'telemetry.json').read_bytes())['rows']
    points = {}
    for row in rows:
        marginal, exact, product = (Fraction(row['rates'][key]) for key in ('marginals','banks','product'))
        key = (float(exact/marginal), float(product/exact))
        points[key] = points.get(key,0)+1
    gains = np.array([key for key in points])
    counts = np.array(list(points.values()))
    shade = [TEAL if x>1 and y==1 else RUST if x==1 and y>1 else INK if x>1 else GREY for x,y in gains]
    landscape.scatter(gains[:,0],gains[:,1],s=10+7*np.sqrt(counts),c=shade,alpha=.85,linewidths=0)
    landscape.text(.985,.958,f'{points.get((1.0,1.0),0)} ties',fontsize=7.2,color=INK)
    landscape.text(1.33,.958,'bank gain',fontsize=7.2,color=TEAL)
    landscape.text(1.025,1.36,'product\noptimism',fontsize=7.2,color=RUST)
    landscape.set_title('(a)  Configurations',loc='left')
    landscape.set(xlabel=r'$t_{\mathrm{B}}/t_{\mathrm{M}}$',ylabel=r'$t_{\times}/t_{\mathrm{B}}$',xlim=(.97,1.53),ylim=(.94,1.54),
                  xticks=[1,1.1,1.2,1.3,1.4,1.5],yticks=[1,1.1,1.2,1.3,1.4,1.5])
    batches = json.loads((RECORDS/'compiled_banks.json').read_bytes())['rows']
    windows.set_title('(b)  MiniFlash windows',loc='left')
    levels = [('independent_within','Independent within each bank'),('exclusive_within','Exactly one ready per bank')]
    for index,(key,label) in enumerate(levels):
        ratios = [Fraction(row['rates']['2'][key][1])/Fraction(row['rates']['2'][key][0]) for row in batches]
        values = sorted(set(ratios))
        left = 0
        for rank,value in enumerate(values):
            share = 100*sum(ratio==value for ratio in ratios)/len(ratios)
            tone = [GREY,'#7FB7AF',TEAL][rank]
            windows.barh(1.3*index,share,left=left,height=.5,color=tone,edgecolor='white',linewidth=.6)
            text = str(value) if value.denominator>1 else str(value.numerator)
            if rank<2:
                windows.text(left+share/2,1.3*index-.42,text,ha='center',va='center',fontsize=7,color=INK)
            else:
                windows.text(left+share/2,1.3*index,rf'$\times${text}  ({share*len(ratios)/100:,.0f})',ha='center',va='center',fontsize=7.5,color='white')
            left += share
    for index,(_,label) in enumerate(levels):
        windows.text(0,1.3*index+.36,label,fontsize=7.5,color=INK,va='bottom')
    windows.set(yticks=[],xlim=(0,100),ylim=(-.68,2.1),
                xlabel='Share of windows (%)')
    windows.tick_params(axis='y',length=0)
    windows.spines['left'].set_visible(False)
    validation = json.loads((RECORDS/'bank_validation.json').read_bytes())['finite_sample']
    sizes = sorted({row['samples_per_bank_per_split'] for row in validation})
    samples.set_title('(c)  Finite records',loc='left')
    styles = {('two1','independent'):(TEAL,'o','-'),('two1','sampled'):(TEAL,'s','--'),
              ('three','independent'):(INK,'o','-'),('three','sampled'):(INK,'s','--')}
    names = {'two1':'Six ports','three':'Seven ports'}
    laws = {'independent':'uniform','sampled':'random'}
    for (layout,law),(tone,marker,style) in styles.items():
        series = [[row['lower95']/row['exact'] for row in validation
                   if (row['layout'],row['law'],row['samples_per_bank_per_split'])==(layout,law,size)] for size in sizes]
        samples.fill_between(sizes,[min(s) for s in series],[max(s) for s in series],color=tone,alpha=.12,linewidth=0)
        samples.plot(sizes,[np.median(s) for s in series],style,color=tone,marker=marker,markerfacecolor='white',
                     label=f'{names[layout]}, {laws[law]}')
    samples.axhline(1,color=RUST,linewidth=.8,linestyle=':')
    samples.set(xscale='log',xticks=sizes,xticklabels=['128','512','2,048','8,192'],ylim=(.2,1.03),
                xlabel='Records per bank',ylabel='Lower bound / exact')
    samples.minorticks_off()
    samples.legend(loc='lower right',fontsize=6.6,handlelength=1.8)
    save(figure,'evidence_landscape')


def main():
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.titleweight':'semibold',
                         'axes.titlepad':7,'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
                         'xtick.major.width':.65,'ytick.major.width':.65,'lines.linewidth':1.5,'lines.markersize':4.5,
                         'legend.frameon':False,'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    summary = json.loads((RECORDS/'assessment_summary.json').read_bytes())
    design(summary)
    traces(summary)
    evidence()
    recording()


if __name__ == '__main__':
    main()
