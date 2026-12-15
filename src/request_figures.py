"""Rebuild service and scheduling plots from archived records only."""

import numpy as np
from matplotlib.lines import Line2D

from figures import AMBER, BLUE, GREEN, GRID, INK, RULE, TARGET, plt, records, store


def grid(axis, direction='x'):
    axis.set_axisbelow(True)
    axis.grid(axis=direction,linewidth=.5,color=GRID)
    axis.tick_params(pad=2.8)
    if direction=='x':
        axis.tick_params(axis='y',length=0,pad=4)
        axis.spines['left'].set_visible(False)


def bridge(axis, left, right, labels, colors, names):
    positions = np.arange(len(left))[::-1]
    axis.set_yticks(positions,labels)
    axis.set_ylim(-.65,len(left)-.35)
    axis.hlines(positions,left,right,color='#92A9B8',linewidth=1.4)
    handles = []
    for values, shade, marker, fill, label in zip((left,right),colors,('o','s'),('white',colors[1]),names):
        axis.plot(values,positions,ls='none',marker=marker,ms=4.6,mew=1.15,mec=shade,mfc=fill)
        handles.append(Line2D([],[],ls='none',marker=marker,ms=4.6,mew=1.15,mec=shade,mfc=fill,label=label))
    axis.legend(handles=handles,loc='lower left',bbox_to_anchor=(-.04,1.005),frameon=False,ncol=2,
                fontsize=7.55,handletextpad=.4,handlelength=1,columnspacing=1.25,borderaxespad=0)
    grid(axis)


def delivery(data):
    chart, axes = plt.subplots(1,2,figsize=(6.5,2.55))
    chart.subplots_adjust(left=.165,right=.985,bottom=.19,top=.78,wspace=.51)
    series = {(row['regime'],row['life'],row['policy']):row['tail'][1] for row in data['summary']}
    regimes = [('branches',1),('independent',3),('independent',1),('opposite',1),('phased',1)]
    tails = [[series[regime+(label,)] for regime in regimes] for label in ('deadline','gate')]
    axis = axes[0]
    bridge(axis,*tails,['Branch loss','Long storage','Independent','Opposite','Phased'],
           (GREEN,AMBER),('Per request','Gates first'))
    axis.set(xlim=(25,80),xticks=[30,40,50,60,70,80],xlabel='99th percentile (slots)')
    for index,(low,high) in enumerate(zip(*tails)):
        for value,delta,color,anchor in ((low,-4.5,GREEN,'right'),(high,4.5,AMBER,'left')):
            axis.annotate(str(value),(value,4-index),xytext=(delta,0),textcoords='offset points',
                          color=color,ha=anchor,va='center',size=7.3)
    workloads = [('adder_n28','Add 28'),('adder_n64','Add 64'),('adder_n118','Add 118'),('adder_n433','Add 433'),
                 ('multiplier_n45','Mul 45'),('multiplier_n75','Mul 75'),('checks','Checks'),('ising','Ising'),
                 ('mix','Matching'),('parity','Parity')]
    rates = []
    for name, label in workloads:
        rows = [row for row in data['records'] if row['policy']=='aggregate' and row['name']==name]
        rates.append([100*np.mean([row['late']/row['requests'] for row in rows]),
                      100*np.mean([max(part[2]/part[1] for part in row['modules']) for row in rows])])
    axis = axes[1]
    bridge(axis,*np.array(rates).T,[item[1] for item in workloads],(BLUE,INK),('All ports','Worst port'))
    axis.set(xlim=(0,15),xticks=[0,3,6,9,12,15],xlabel='Late under aggregate protection (%)')
    axis.axhline(3.5,color=GRID,lw=.65)
    for axis,label in zip(axes,['(a)  Injection delay','(b)  Uneven service']):
        axis.set_title(label,loc='left',fontsize=8.8,weight='semibold',pad=19)
    store(chart,'requests')


def reservation(data):
    chart,axis = plt.subplots(figsize=(3.18,1.92))
    chart.subplots_adjust(left=.342,right=.935,bottom=.235,top=.955)
    grid(axis)
    positions = [3.5,2.5,1,0]
    for position,row in zip(positions,data['cells']):
        mean,lower,upper = row['saving'][0]
        shade = BLUE if row['law']=='independent' else GREEN
        axis.hlines(position,0,mean,color=shade,lw=2.6,alpha=.19)
        axis.hlines(position,lower,upper,color=shade,lw=1.7)
        axis.vlines([lower,upper],position-.09,position+.09,color=shade,lw=.82)
        axis.plot(mean,position,'o' if row['law']=='independent' else 's',ms=4.3,mfc='white',mec=shade,mew=1.25)
        axis.annotate(f'{mean:.2f}',(upper,position),xytext=(4,0),textcoords='offset points',va='center',size=7.5,color=shade)
    axis.set(xlim=(0,12.2),ylim=(-.6,4.1),xticks=[0,2,4,6,8,10,12],xlabel='Circuit time saved (%)')
    axis.set_yticks(positions,['8   Independent','8   Branch loss','16   Independent','16   Branch loss'])
    axis.axhline(1.75,color=GRID,lw=.6)
    store(chart,'reservation')


def concentration(data):
    levels = [row['share'] for row in data['fixed']]
    means,lower,upper = np.array([row['late'] for row in data['fixed']]).transpose(2,0,1)
    chart,axis = plt.subplots(figsize=(3.18,1.98))
    chart.subplots_adjust(left=.16,right=.72,bottom=.24,top=.966)
    grid(axis,'y')
    axis.set(xlim=(-1,41),ylim=(-2,41),xticks=[0,10,20,30,40],yticks=[0,10,20,30,40],
             xlabel='Redirection probability (%)',ylabel='Late requests (%)')
    positions = 100*np.array(levels)
    for index,label,shade,style,marker in [(0,'Aggregate',BLUE,'-','s'),(1,'Priority',AMBER,'--','^'),(2,'Selective',GREEN,'-','o')]:
        mean = means[:,index]
        axis.fill_between(positions,lower[:,index],upper[:,index],color=shade,alpha=.14,linewidth=0)
        axis.plot(positions,mean,ls=style,color=shade,lw=1.3,marker=marker,ms=4,mew=.95,
                  mfc='white' if index!=2 else shade,clip_on=False)
        axis.annotate(label,(40,mean[-1]),xytext=(5,[0,3,-2][index]),textcoords='offset points',size=7.5,va='center',color=shade)
    store(chart,'concentration')


def schedule(data):
    chart,axis = plt.subplots(figsize=(3.18,2.09))
    chart.subplots_adjust(left=.34,right=.957,bottom=.23,top=.818)
    grid(axis)
    axis.axvline(0,color=RULE,lw=.85)
    random = np.random.default_rng(837274)
    positions = np.array([3.55,2.55,1,0])
    for width_index,width in enumerate((8,16)):
        draws = random.integers(8,size=(3000,4,8))
        for law_index,law in enumerate(('independent','branches')):
            rows = [row for row in data['records'] if row['ports']==width and row['regime']==law]
            estimates = []
            for start in range(0,len(rows),8):
                batch = rows[start:start+8]
                assert [row['draw'] for row in batch]==list(range(8))
                values = np.array([row['times'][2:5] for row in batch])
                means = np.vstack([values.mean(0),values[draws[:,batch[0]['trial']]].mean(axis=1)])
                estimates.append(100*(1-means[:,2:3]/means[:,:2]))
            pooled = np.mean(estimates,axis=0)
            point = pooled[0]
            row_index = 2*width_index+law_index
            assert np.allclose(point,data['contrasts'][row_index]['average'][2:4])
            print('Paired savings',width,law,point.round(3),np.quantile(pooled[1:],[.025,.975],axis=0).round(3))
            for variant,shade,marker,label in [(0,BLUE,'o','Circuit order'),(1,GREEN,'s','Nominal time')]:
                level = positions[row_index]+(.145 if not variant else -.145)
                left,right = np.quantile(pooled[1:,variant],[.025,.975])
                axis.hlines(level,left,right,color=shade,lw=1.55)
                axis.plot(point[variant],level,marker,ms=4.3,mec=shade,mew=.95,mfc='white' if not variant else shade,
                          label=label if not row_index else None)
    axis.set(xlim=(-1.5,7.6),ylim=(-.55,4.12),xticks=[0,2,4,6],xlabel='Circuit time saved (%)')
    axis.set_yticks(positions,['8   Independent','8   Branch loss','16   Independent','16   Branch loss'])
    axis.axhline(1.775,color=GRID,lw=.65)
    axis.legend(loc='lower center',bbox_to_anchor=(.29,1.015),frameon=False,ncol=2,borderaxespad=0,
                fontsize=7.55,handletextpad=.4,handlelength=1,columnspacing=1.4)
    store(chart,'schedule')


def overlap(data):
    rows = np.array(data['overlap'])
    chart,axis = plt.subplots(figsize=(3.18,2.02))
    chart.subplots_adjust(left=.155,right=.948,bottom=.22,top=.825)
    grid(axis,'y')
    for rate,shade,marker,line in zip(np.unique(rows[:,0]),[INK,BLUE,GREEN,AMBER],['o','s','^','D'],['-','--','-.',':']):
        _,skew,rank,optimal,_ = rows[rows[:,0]==rate].T
        axis.plot(skew,100*(1-optimal/rank),line,color=shade,marker=marker,mfc='white',ms=3.5,lw=1.2,label=f'{rate:g}')
    axis.set(xlim=(.99,2.03),ylim=(-.8,18),xticks=[1,1.25,1.5,1.75,2],yticks=[0,4,8,12,16],
             xlabel='Heavy-to-light traffic ratio',ylabel='Wait saved (%)')
    axis.legend(loc='lower center',bbox_to_anchor=(.49,1),frameon=False,ncol=4,columnspacing=.95,
                borderaxespad=0,fontsize=7.5,handletextpad=.35,handlelength=1.4)
    store(chart,'overlap')


def horizon(data):
    chart,axis = plt.subplots(figsize=(3.18,1.67))
    chart.subplots_adjust(left=.19,right=.96,bottom=.29,top=.95)
    grid(axis)
    labels = []
    for position,row in enumerate(data['summary']):
        mean,lower,upper = row['saved'][0]
        labels.append(str(row['life']))
        axis.hlines(position,lower,upper,color=BLUE,lw=1.6)
        axis.vlines([lower,upper],position-.08,position+.08,color=BLUE,lw=.9)
        axis.plot(mean,position,'o',ms=4.4,mfc='white',mec=BLUE,mew=1.2)
        axis.annotate(f'{mean:.2f}',(upper,position),xytext=(4,0),textcoords='offset points',va='center',size=7.5,color=INK)
    axis.set(ylim=(2.52,-.52),xlim=(5.9,7.83),xticks=[6,6.5,7,7.5],
             xlabel='Circuit time saved (%)',ylabel='Extra slots')
    axis.set_yticks(range(len(labels)),labels)
    store(chart,'horizon')


def phase_comparisons(data):
    rows = data['records']
    families = [('distance','Distance'),('reed','Decoding'),('prefix','Prefix'),('fenwick','Fenwick'),
                ('occupation','Occupation'),('ising','Ising'),('qft','Fourier')]
    costs = []
    speeds = []
    for family,label in families:
        group = [row for row in rows if row['family'].startswith(family)]
        pairs = np.array([row['traffic'] for row in group])
        duration = np.array([row['runs'] for row in group]).mean(1)[:,5,:]
        assert np.all(pairs[:,5]<=pairs[:,:5].min(1))
        costs.append(100*(1-pairs[:,5:6]/pairs[:,[2,4]]).mean(0))
        assert data['clocks'][5:9]==['chain','frame','overlap','immediate_parallel']
        speeds.append(100*(1-duration[:,7:8]/duration[:,[8,5]]).mean(0))
    for scores,labels,axis_label,limit,name in [
            (costs,['Distinct parities','Fixed sites'],'Bell pairs saved (%)',65,'phase-cost'),
            (speeds,['Forward only','Full schedule'],'Block time saved (%)',25,'phase-time')]:
        chart,axis = plt.subplots(figsize=(3.28,2.23))
        chart.subplots_adjust(left=.27,right=.97,bottom=.22,top=.83)
        grid(axis)
        levels = np.arange(len(families))
        values = np.array(scores)
        for index,shade in enumerate([BLUE,AMBER]):
            axis.barh(levels+(index-.5)*.32,values[:,index],height=.27,color=shade,label=labels[index],zorder=3)
        axis.set(xlim=(0,limit),ylim=(len(families)-.5,-.5),xlabel=axis_label)
        axis.set_yticks(levels,[label for family,label in families])
        axis.set_xticks(np.arange(0,limit+1,15 if limit==65 else 5))
        axis.tick_params(axis='y',length=0,pad=4)
        axis.legend(loc='lower center',bbox_to_anchor=(.42,1.01),frameon=False,ncol=2,
                    columnspacing=1.1,handlelength=1.1,handletextpad=.5,fontsize=7.4,borderaxespad=.1)
        if name=='phase-cost':
            for level in levels:
                if not values[level].any():
                    axis.text(1.2,level,'0',va='center',fontsize=7.2,color=RULE)
        store(chart,name)


def circuit_times(data):
    chart,axis = plt.subplots(figsize=(3.27,2.02))
    chart.subplots_adjust(left=.31,right=.97,bottom=.24,top=.85)
    grid(axis)
    stats = data['statistics']
    series = [('0.35_logical_',5,'Logical'),('0.7_logical_',5,'Double load'),
              ('0.35_synthesis_',5,'Synthesized'),('initial_',1,'Rebalanced')]
    axis.axhline(1.5,lw=.6,color=GRID)
    for family,offset,shade,marker,label in [('ising',-.16,BLUE,'o','Ising'),('qft',.16,AMBER,'s','Fourier')]:
        centers = np.arange(len(series))+offset
        means = np.array([stats[key+family]['mean'][index] for key,index,title in series])
        bounds = np.array([np.array(stats[key+family]['limits'])[:,index] for key,index,title in series]).T
        axis.errorbar(means,centers,xerr=np.abs(bounds-means),fmt=marker,markersize=3.8,color=shade,
                      mew=.95,elinewidth=1.1,capsize=2.4,label=label,zorder=3)
    axis.set(ylim=(3.5,-.5),xlim=(0,21),xticks=[0,5,10,15,20],xlabel='Circuit time saved (%)')
    axis.set_yticks(range(len(series)),[title for key,index,title in series])
    axis.legend(loc='lower center',bbox_to_anchor=(.44,1.02),frameon=False,ncol=2,fontsize=7.6,
                columnspacing=1.5,handlelength=1,handletextpad=.4,borderaxespad=0)
    store(chart,'phase-end')


def memory_savings(data):
    chart,axis = plt.subplots(figsize=(3.27,1.88))
    chart.subplots_adjust(left=.246,right=.968,bottom=.259,top=.83)
    grid(axis)
    names = ('Boolean','Fourier','Ising','SATLIB')
    rows = [data['summary'][name] for name in names]
    centers = np.arange(len(names))
    duration = np.array([row['mean'][0] for row in rows])
    interval = np.array([np.array(row['ci'])[:,0] for row in rows]).T
    pairs = np.array([row['traffic'][0] for row in rows])
    assert data['comparisons']['full']==[4,0] and sum(row['cases'] for row in rows)==504
    axis.axhline(2.5,lw=.7,color=GRID)
    axis.barh(centers+.165,pairs,height=.25,color=AMBER,zorder=3)
    axis.barh(centers-.165,duration,height=.25,color=BLUE,zorder=3)
    axis.errorbar(duration,centers-.165,xerr=np.abs(interval-duration),fmt='none',ecolor=INK,
                  elinewidth=.9,capsize=2.2,capthick=.8,zorder=4)
    for index in range(3):
        values,offset,shade = (duration,-.165,BLUE) if index==1 else (pairs,.165,AMBER)
        if values[index]<1:
            axis.annotate(f'{values[index]:.2f}',(values[index],centers[index]+offset),xytext=(4,0),
                          textcoords='offset points',va='center',fontsize=7.0,color=shade)
    axis.set(xlim=(0,20.6),ylim=(3.54,-.54),xticks=[0,5,10,15,20],xlabel='Reduction (%)')
    axis.set_yticks(centers,names)
    handles = [Line2D([],[],color=shade,lw=3.5,solid_capstyle='butt',label=label)
               for shade,label in [(BLUE,'Circuit time'),(AMBER,'Bell pairs')]]
    axis.legend(handles=handles,loc='lower center',bbox_to_anchor=(.42,1.015),frameon=False,ncol=2,
                fontsize=7.6,columnspacing=1.4,handlelength=1.1,handletextpad=.45,borderaxespad=0)
    store(chart,'phase-memory')


def mesh_time(data):
    sizes = [8,16,32,64]
    times = []
    for size in sizes:
        cohort = [row for row in data['records'] if row['width']==160 and row['size']==size]
        assert len(cohort)==12
        duration = np.array([row['runs'] for row in cohort])[:,:,:,0].mean(1)
        times.append(100*(1-duration[:,6:7]/duration[:,[0,4]]).mean(0))
    chart,axis = plt.subplots(figsize=(3.27,1.96))
    chart.subplots_adjust(left=.19,right=.966,bottom=.24,top=.82)
    grid(axis,'y')
    axis.set_xticks(range(4),sizes)
    axis.set(xlim=(-.13,3.12),ylim=(0,24),yticks=[0,5,10,15,20],xlabel='Processors',ylabel='Time saved (%)')
    for column,shade,symbol,style,label in [(0,AMBER,'s','--','Delivery when due'),(1,BLUE,'o','-','Refined load rule')]:
        axis.plot(range(4),np.array(times)[:,column],color=shade,ls=style,marker=symbol,ms=4.3,mew=1.0,
                  mfc='white' if column==0 else shade,lw=1.33,label=label,clip_on=False)
    axis.legend(loc='lower center',bbox_to_anchor=(.44,1.005),frameon=False,ncol=3,fontsize=7.2,
                columnspacing=.86,handlelength=1.7,handletextpad=.38,borderaxespad=0)
    store(chart,'mesh-time')


def build():
    TARGET.mkdir(parents=True,exist_ok=True)
    data = records('request_study')
    delivery(data)
    overlap(data)
    summary = records('service_summary')
    reservation(summary)
    concentration(summary)
    schedule(records('schedule_study'))
    horizon(records('horizon_study'))
    phase_comparisons(records('phase_service'))
    circuit_times(records('phase_pipeline'))
    memory_savings(records('phase_interval_study'))
    mesh_time(records('mesh_study'))


if __name__=='__main__':
    build()
