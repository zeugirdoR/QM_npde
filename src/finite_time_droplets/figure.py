import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np,json
from pathlib import Path
from results import read,vec
from readout import SS
rows=[r for r in read() if r['cohort']=='main']
study=json.loads(Path('readout.json').read_text())
ink='#162d41';gray='#506577';green='#00786b';orange='#ae460e';blue='#2862a5';grid='#dbe3ea'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray})
fig=plt.figure(figsize=(12.2,6.5),facecolor='white')
fig.text(.038,.913,'Early stopping helps, but readout costs accuracy',size=21,weight='bold')
fig.text(.039,.854,'256 fresh paired data sets   /   Mean Hellinger distance to the continuous truth   /   Smaller values are better',size=11.5,color=gray)
a=fig.add_axes([.097,.225,.377,.475]);b=fig.add_axes([.563,.225,.396,.475])
for ax in [a,b]:
    ax.set_xscale('log',base=2)
    ax.set_ylim(.146,.172)
    ax.set_yticks(np.arange(.15,.171,.005))
    ax.grid(axis='both',color=grid,lw=.8)
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
a.set_ylabel('Mean Hellinger distance',labelpad=8)
a.set_xlim(.57,25);a.set_xticks([.75,1,2,4,8,16],['0.75','1','2','4','8','16'])
a.set_xlabel('Median CPU time per fitted table (ms)',labelpad=9)
b.set_xlim(50000,22000000);b.set_xticks(SS,['65,536','262k','1.05m','4.19m','16.8m'])
b.set_xlabel('Shots used to return one final table',labelpad=9)
fig.text(.097,.773,'Speed and accuracy',size=14,weight='bold')
fig.text(.097,.728,'Ideal probability tables except for the sampled fit',size=10.2,color=gray)
fig.text(.563,.773,'What additional shots buy',size=14,weight='bold')
fig.text(.563,.728,'Same fits, eight new readouts at each budget',size=10.2,color=gray)
for k,title,color,delta,ha in [('ordered','Ordered pulses',green,(0,-14),'center'),('shortcut','',green,(0,0),'center'),('fast','Compact\nclassical',blue,(-5,10),'left'),('direct','Broad spectral',blue,(7,-4),'left'),('gaussian','Gaussian',blue,(7,-3),'left'),('walsh','Walsh',blue,(0,9),'center'),('sampled','Sampled\nDroplets',orange,(-9,-10),'right')]:
    x=np.median(vec(rows,k,'ms'));y=vec(rows,k).mean()
    if k=='shortcut':continue
    a.scatter([x],[y],marker='o' if color==blue else 'D',s=60,color=color,edgecolors='white',linewidths=1,zorder=4)
    a.annotate(title,(x,y),textcoords='offset points',xytext=delta,ha=ha,color=color,fontsize=10,weight='bold')
for key,label,color in [('finite','Shots choose the stop',orange),('exact','Exact stop selection',green)]:
    h=[np.mean([r[key][str(s)] for r in study]) for s in SS]
    b.plot(SS,h,marker='o',lw=2,color=color,ms=6,label=label)
b.axhline(vec(rows,'fast').mean(),color=blue,ls='--',lw=1.5,label='Compact classical')
b.legend(loc='upper right',bbox_to_anchor=(1,.99),fontsize=9.7,frameon=False,labelcolor='linecolor')
fig.text(.039,.082,'Timings include fitting and table output on a CPU. Quantum hardware time was not measured. The sampled fit uses 65,536 shots per circuit.',size=9.8,color=gray)
fig.text(.039,.042,'An exact classical formula reproduces the ordered pulses at the same accuracy, with a median runtime of 2.13 ms.',size=9.8,color=gray)
fig.savefig('transient_comparison.png',dpi=165)
