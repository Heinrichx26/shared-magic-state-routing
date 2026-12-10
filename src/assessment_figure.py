"""Render the assessment figure from saved results."""

import json
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'results/assessment'
    summary=json.loads((folder/'full/assessment_summary.json').read_bytes())
    samples=json.loads((folder/'full/decision_samples.json').read_bytes())['rows']
    destination=folder/'figures'
    destination.mkdir(exist_ok=True)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
                         'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65,'pdf.fonttype':42,
                         'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    teal='#087F79'
    slate='#41546A'
    ochre='#A14D20'
    canvas, axes=plt.subplots(2,2,figsize=(6.65,4.65),layout='constrained')
    design, queue_panel, validation, paths=axes.ravel()
    for panel, title in zip(axes.ravel(),['(a)  Factory budget','(b)  Equal-budget queues','(c)  Validation sample','(d)  Specified injection ports']):
        panel.set_title(title,loc='left',fontweight='semibold',pad=8)
        panel.tick_params(length=3,pad=3)
    frontier=summary['model']['frontier']
    budgets=list(range(2,7))
    for key,label,marker,color,style in [('banks','Bank records','o',teal,'-'),('marginals','Single outputs','s',slate,'--')]:
        rates=[float(Fraction(frontier[index][key])) for index in budgets]
        design.plot(budgets,rates,style,marker=marker,label=label,color=color,markersize=4.4,markerfacecolor='white',linewidth=1.5)
    design.axhline(.2,color=ochre,linewidth=.85,linestyle=':',zorder=0)
    design.text(2.04,.196,'Target',color=ochre,va='top',fontsize=7)
    design.set(xlabel='Enabled factories',ylabel='Guaranteed load factor',xticks=budgets,ylim=(.073,.239),yticks=[.08,.12,.16,.20,.24])
    design.legend(loc='lower right',fontsize=7,handlelength=1.5)
    queues=json.loads((folder/'full/decision_queues.json').read_bytes())
    for group,label,mark,color in [('product_tie','Alternative five sites','s',slate),('certified','Certified five sites','o',teal)]:
        values=[[sum(sample) for sample in row['configurations'][group]['backlogs']] for row in queues['rows'] if row['law']=='bottleneck']
        medians=np.median(values,axis=0)
        queue_panel.plot(queues['checkpoints'],medians,marker=mark,color=color,markerfacecolor='white',markersize=4.4,linewidth=1.5,label=label)
    queue_panel.set(xscale='log',yscale='log',xlabel='Logical epochs',ylabel='Median pending requests',
                    xticks=queues['checkpoints'],xticklabels=['4,096','16,384','65,536'],yticks=[10,100,1000],ylim=(6,6500))
    queue_panel.minorticks_off()
    queue_panel.legend(loc='upper left',fontsize=7,handlelength=1.5)
    sizes=sorted({row['samples_per_bank_per_split'] for row in samples})
    distributions=[[row['radial_lower95'] for row in samples if row['samples_per_bank_per_split']==size] for size in sizes]
    validation.boxplot(distributions,positions=np.arange(len(sizes)),widths=.47,patch_artist=True,showfliers=False,
                                  whis=(0,100),medianprops={'color':teal,'linewidth':1.7},
                                  boxprops={'edgecolor':teal,'facecolor':'#D3E9E6','linewidth':1},
                                  whiskerprops={'color':teal},capprops={'color':teal})
    validation.axhline(.2,color=ochre,linewidth=.85,linestyle=':')
    validation.axhline(5/24,color=slate,linewidth=.85,linestyle='--')
    validation.text(.04,5/24+.0012,'Exact',color=slate,fontsize=7)
    validation.text(.04,.1991,'Target',color=ochre,va='top',fontsize=7)
    validation.set(xlabel='Records per bank per split',ylabel='Lower 95% confidence bound',ylim=(.158,.215),
                   xticks=np.arange(len(sizes)),xticklabels=['512','2,048','8,192','32,768'],yticks=[.16,.18,.20])
    validation.set(ylim=(.174,.212),yticks=[.18,.19,.20,.21])
    palette={'marginal':slate,'bank':teal}
    for level,(study,label) in enumerate([('puremagic','Test circuits'),('public_arithmetic','QASMBench')]):
        marginal,bank,synchronous=summary['traces']['groups'][study]['port_counts']
        shares=np.array([marginal,bank])*100/synchronous
        paths.plot(shares,[level,level],color='#9EAEB9',linewidth=2,zorder=1)
        for percent,marker,color,group in zip(shares,['s','o'],palette.values(),['Single outputs','Bank records']):
            paths.scatter(percent,level,marker=marker,color=color,s=23,zorder=3,label=group if level==0 else None)
        paths.text(76,level+.16,label,fontsize=8)
    paths.axvline(100,color=slate,linewidth=.8,linestyle=':')
    paths.set(xlabel='Share of synchronized service (%)',xlim=(75,102),xticks=[75,80,85,90,95,100],yticks=[],ylim=(-.72,1.53))
    paths.spines['left'].set_visible(False)
    paths.legend(loc='lower left',fontsize=7,ncols=2,handletextpad=.25,columnspacing=.55)
    for extension in ['pdf','svg']:
        canvas.savefig(destination/f'bank_service.{extension}',bbox_inches='tight',pad_inches=.04)
    plt.close(canvas)


if __name__=='__main__':
    main()
