"""Static scientific comparison. Mean paired differences with one standard error."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
rows=json.loads(Path('trials.json').read_text())
precision=json.loads(Path('sensitivity.json').read_text())
assert all(a['seed']==b['seed'] for a,b in zip(rows,precision))
names={'curve':'2D curved ridge','chain':'4D chain','mixture':'4D mixture','joint':'6D interaction'}
cases=list(dict.fromkeys((r['law'],r['N']) for r in rows))
ink='#132d3e';gray='#4c6070';blue='#125ba2';teal='#087c74';orange='#bb480e'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':ink})
fig=plt.figure(figsize=(11.6,6.55),facecolor='white')
ax=fig.add_axes([.242,.204,.714,.58])
for i in range(0,8,2):
    if i%4==0:ax.axhspan(i-.5,i+1.5,color='#f2f6f8',zorder=-2)
ax.set_xlim(-.004,.125);ax.set_ylim(7.6,-.6)
ax.set_xticks(np.arange(0,.121,.02))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<1e-8 else f'+{v:.2f}'))
ax.grid(axis='x',color='#d5e0e6',lw=.8,zorder=-1)
ax.axvline(0,color=ink,lw=1.1)
ax.tick_params(which='both',length=0,pad=6)
for s in ax.spines.values():s.set_visible(False)
ax.set_yticks([])
ax.set_xlabel('Mean increase in Hellinger distance over classical Walsh     •     Smaller is better',labelpad=10)
for i,(law,n) in enumerate(cases):
    idx=[k for k,r in enumerate(rows) if r['law']==law and r['N']==n]
    vals=np.array([[rows[k]['scores'][x]['H'] for x in ('walsh','phase','exact')]+[precision[k]['8192']['H']] for k in idx])
    ax.text(-.012,i,f'{n:,}',ha='right',va='center',color=gray,transform=ax.get_yaxis_transform())
    if i%2==0:ax.text(-.307,i+.50,names[law],ha='left',va='center',weight='bold',transform=ax.get_yaxis_transform())
    for off,j,marker,color in ((-.225,1,'o',orange),(0,3,'s',blue),(.225,2,'D',teal)):
        delta=vals[:,j]-vals[:,0]
        ax.errorbar(delta.mean(),i+off,xerr=delta.std(ddof=1)/4,fmt=marker,color=color,lw=1.5,capsize=2,ms=5.5,markeredgecolor='white',markeredgewidth=.55,zorder=4)
fig.text(.023,.927,'More precise pulse scores leave an accuracy gap',size=21,weight='bold')
fig.text(.024,.875,'Every group mean favors the classical Walsh estimator, even with exact pulse scores.',size=12,color=gray)
fig.text(.024,.800,'TEST DENSITY',weight='bold',size=9,color=gray)
fig.text(.232,.800,'ROWS',weight='bold',size=9,color=gray,ha='right')
legend=[Line2D([0],[0],marker=m,label=t,markersize=7,color=c,linestyle='none') for m,c,t in [('o',orange,'1,024 phase values'),('s',blue,'8,192 phase values'),('D',teal,'Exact scores, classical evaluation')]]
fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.245,.784),frameon=False,ncol=3,handletextpad=.3,columnspacing=1.7,borderaxespad=0,fontsize=10)
fig.text(.024,.065,'Each point uses 16 paired data sets. Whiskers show one paired standard error. Loss is evaluated against continuous truth.',size=9.7,color=gray)
fig.text(.024,.033,'The comparison uses ideal fitted probabilities before final sampling. The 8,192-value run is a sensitivity check on the same data.',size=9.7,color=gray)
fig.savefig('gain_comparison.png',dpi=175)
