from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import json,numpy as np
from scipy.stats import t
from analyze import read,vec,strata
r=[x for x in read() if x['cohort']=='main']
d=[x for x in json.loads(Path('depth.json').read_text()) if x['cohort']=='main']
ink='#18344c';muted='#4e6374';sea='#057b73';clay='#ac471b';blue='#245aa2';grid='#d8e2e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(12.3,6.35),facecolor='white')
fig.text(.035,.92,'Coherent memory changes the estimate, but the classical fit leads overall',fontsize=16,weight='bold')
fig.text(.035,.857,'256 paired data sets   /   Mean Hellinger distance to the continuous density   /   Lower is better',fontsize=11.4,color=muted)
fig.text(.035,.77,'Does a longer interaction help?',weight='bold',fontsize=13)
fig.text(.035,.719,'Exact output probabilities, with no measurement noise',color=muted)
fig.text(.529,.77,'Where does the estimator gain or lose?',weight='bold',fontsize=13)
fig.text(.529,.719,'One return minus the compact classical estimator',color=muted)
a=fig.add_axes([.09,.233,.361,.43]);b=fig.add_axes([.672,.233,.294,.43])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
a.set_xlim(-.35,4.42);a.set_ylim(.1474,.1596);a.grid(axis='y',color=grid,linewidth=.7)
names=['1','2','4','8','12']
a.set_xticks(range(5),names);a.set_yticks([.15,.152,.154,.156,.158]);a.yaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x:.3f}'))
v=[vec(d,k).mean() for k in names]
a.plot(range(5),v,'o-',lw=1.9,ms=7,color=sea)
for i,value in enumerate(v):
    a.text(i,value+(-.00097 if i==1 else .00055),'%.4f'%value,ha='center',weight='bold',color=sea,fontsize=9.5)
base=vec(r,'fast').mean()
a.axhline(base,ls='--',color=blue,lw=1.5)
a.text(-.23,base+.00042,'Compact classical   %.4f'%base,weight='bold',color=blue)
a.set_xlabel('Coherent returns to the same memory',labelpad=11)
b.set_ylim(7.64,-.82);b.set_xlim(-.0078,.036);b.grid(axis='x',color=grid,lw=.7)
b.axvline(0,color=ink,lw=1.15);b.set_xticks([0,.01,.02,.03]);b.xaxis.set_major_formatter(FuncFormatter(lambda x,i:'0' if x==0 else f'{x:+.2f}'))
labels=[];lookup=dict(curve='2D ridge',mixture='4D mixture',chain='4D chain',joint='6D interaction')
for i,(law,n,rows) in enumerate(strata(r)):
    labels.append('%s   %s'%(lookup[law],f'{n:,}'))
    x=vec(rows,'memory')-vec(rows,'fast')
    half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    c=sea if x.mean()<0 else clay
    b.errorbar(x.mean(),i,xerr=half,marker='o',markersize=6.1,color=c,capthick=1.1,capsize=3,lw=1.55,zorder=3)
    if i in (1,3,5):b.axhline(i+.5,color=grid,lw=.8)
b.set_yticks(range(8),labels,fontsize=9.4);b.set_xlabel('Mean paired difference in Hellinger distance',labelpad=11)
fig.text(.035,.085,'Right panel    Negative values favor the Droplet. Whiskers show nominal 95% paired intervals across 32 trials per setting.',color=muted,fontsize=10.1)
fig.text(.035,.038,'The larger gaps in the 4D chain and mixture at 4,096 observations account for most of the overall difference.',color=ink,fontsize=10.1)
fig.savefig('persistent_comparison.png',dpi=155)
