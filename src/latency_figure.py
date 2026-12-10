"""Plot complete-circuit measurements, reading saved summaries only."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT=Path(__file__).resolve().parents[1]


def draw():
    source=ROOT/'results/assessment/full';dest=ROOT/'article/figures';dest.mkdir(exist_ok=True,parents=True)
    gradient=json.loads((source/'gradient_sensitivity.json').read_bytes()); tasks=json.loads((source/'application_summary.json').read_bytes())['cohorts']
    interleaved=json.loads((source/'interleaved_shots.json').read_bytes())['records']
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.6,'axes.spines.top':False,
                         'axes.spines.right':False,'xtick.major.width':.55,'ytick.major.width':.55,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,(left,right)=plt.subplots(1,2,figsize=(6.8,2.45),layout='constrained',gridspec_kw={'width_ratios':[1.13,1],'wspace':.13})
    teal,blue='#12696c','#40566f'
    values=[row for row in gradient['rows'] if row['multiple']==8192]; assert len(values)==5
    left.set_title('(a)  Gradient measurement',loc='left',fontsize=9,fontweight='bold',pad=7)
    left.axhline(0,color='#9aa2a6',lw=.6,zorder=0)
    for key,color,marker,style,label in [('original',teal,'o','-','One patch / port'),('swapped',blue,'s','--','One patch, ports exchanged')]:
        xs=[row['fraction'] for row in values]; estimates=[row['contrasts'][key] for row in values]
        ys=[rec['pct'] for rec in estimates]; errors=[[val-rec['interval'][0] for val,rec in zip(ys,estimates)], [rec['interval'][1]-val for val,rec in zip(ys,estimates)]]
        left.errorbar(xs,ys,yerr=errors,fmt=marker,linestyle=style,lw=1.25,ms=3.8,capsize=2,color=color,label=label,markerfacecolor='white' if key=='swapped' else color)
    measured=[row for row in interleaved if row['shots_per_weight']==8192 and row['readout']==11 and row['patches_per_port']==2]
    ys=[row['reduction_pct'] for row in measured]
    errors=[[row['reduction_pct']-row['interval'][0] for row in measured],[row['interval'][1]-row['reduction_pct'] for row in measured]]
    left.errorbar([row['mixture'] for row in measured],ys,yerr=errors,fmt='D',linestyle='-.',lw=1.25,ms=3.7,capsize=2,
                  color='#a4532c',markerfacecolor='white',label='Two patches / port')
    left.legend(loc='upper left',bbox_to_anchor=(0.02,.98),frameon=False,fontsize=7.3,handlelength=2,borderaxespad=0,labelspacing=.28)
    left.set(xlim=(-.05,1.05),ylim=(-.48,7.14),yticks=[0,2,4,6],xticks=[0,.25,.5,.75,1],xlabel='Mixture weight on limiting supply law',ylabel='Time reduction (%)')
    right.set_title('(b)  Buffered factories',loc='left',fontsize=9,fontweight='bold',pad=7)
    right.axhline(0,color='#9aa2a6',lw=.6,zorder=0)
    levels=[('independent',0.),('partial',.5),('synchronous',1.)]
    for (group,metric,color,marker,shift,label) in [('suite','circuit',teal,'o',-.025,'31 compiled circuits'),('spin','measurement_task',blue,'s',.025,'Ising-chain sampling')]:
        xs=[];ys=[];lows=[];highs=[]
        for key,fraction in levels:
            result=tasks[group][key][metric]['information']; low,high=result['paired_interval']; mean=result['replay_pct']
            xs.append(fraction+shift);ys.append(mean);lows.append(mean-low);highs.append(high-mean)
        right.errorbar(xs,ys,yerr=[lows,highs],fmt=marker,linestyle='-' if marker=='o' else '--',lw=1.25,ms=3.8,capsize=2,color=color,label=label,markerfacecolor=color if marker=='o' else 'white')
    right.legend(loc='upper left',bbox_to_anchor=(0.02,.98),frameon=False,fontsize=7.3,handlelength=2,borderaxespad=0,labelspacing=.28)
    right.set(xlim=(-.12,1.12),xticks=[0,.5,1],xticklabels=['0','0.5','1'],ylim=(-.62,1.75),yticks=[-.5,0,.5,1,1.5],xlabel='Within-domain synchrony',ylabel='Time reduction (%)')
    for suffix in ('pdf','svg'):
        fig.savefig(dest/('circuit_latency.'+suffix),metadata={'Creator':'Matplotlib'},bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


if __name__=='__main__':
    draw()


