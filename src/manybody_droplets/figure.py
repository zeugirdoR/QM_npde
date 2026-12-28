import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import json
import numpy as np
from analysis import read,vec,parts
r=read();bs=json.loads(Path('bonds.json').read_text());byseed={z['seed']:z for z in bs}
rows=[a for a in r if a['cohort']=='main']
ink='#142f46';muted='#465d70';teal='#007b72';rust='#ab451d';blue='#2659a5';grid='#dce4ec'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(12.6,6.9),facecolor='white')
fig.text(.032,.92,'A many-body detector improves the fit and admits an exact classical formula',weight='bold',fontsize=16.5)
fig.text(.033,.864,'256 paired data sets   /   2, 4 and 6 dimensions   /   Smaller Hellinger distance is better',color=muted,fontsize=12)
fig.text(.033,.778,'What the detector changes',weight='bold',fontsize=13)
fig.text(.033,.731,'Mean Hellinger distance to the continuous density',color=muted,fontsize=10.3)
fig.text(.559,.778,'How much of the joint state matters?',weight='bold',fontsize=13)
fig.text(.559,.731,'Each point compares one fit with the compact classical estimator.',color=muted,fontsize=10.3)
a=fig.add_axes([.201,.208,.276,.48]);b=fig.add_axes([.611,.208,.352,.48])
for ax in [a,b]:
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a.set_xlim(.139,.261);a.set_ylim(5.7,-.7)
a.set_xticks([.15,.18,.21,.24]);a.xaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x:.2f}'))
a.grid(axis='x',color=grid,lw=.8)
labels=[('raw','No coupling',muted),('blind','Uniform dephasing',muted),('flag','One-bit record',muted),('tag','Full mode record',teal),('sampled','With finite shots',rust),('fast','Compact classical',blue)]
a.set_yticks(np.arange(len(labels)),[z[1] for z in labels])
for i,(k,t,c) in enumerate(labels):
    val=vec(rows,k).mean();a.hlines(i,.14,val,color=c,alpha=.35,lw=2.8)
    a.scatter(val,i,s=62,color=c,marker='D' if k=='tag' else 'o',zorder=4)
    a.text(val+.004,i,f'{val:.4f}',va='center',color=c,weight='bold')
    a.get_yticklabels()[i].set_color(c)
    if k in ('tag','fast'):a.get_yticklabels()[i].set_fontweight('bold')
a.set_xlabel('Mean Hellinger distance',labelpad=10)
b.set_xscale('log');b.set_xlim(.7,5300);b.set_ylim(-.019,.052)
b.grid(color=grid,lw=.75);b.axhline(0,color=ink,lw=1.1,ls='--')
b.set_xticks([1,10,100,1000,3000],['1','10','100','1,000','3,000'])
b.set_yticks([-.01,0,.01,.02,.03,.04,.05])
b.yaxis.set_major_formatter(FuncFormatter(lambda x,i:'0' if abs(x)<1.e-9 else f'{x:+.2f}'.replace('-','−')))
b.minorticks_off()
for law,label,c,marker in [('curve','Ridge',blue,'o'),('chain','Chain',teal,'D'),('mixture','Mixture',rust,'^'),('joint','Six-way','#7358a5','s')]:
    batch=[x for x in rows if x['law']==law]
    b.scatter([byseed[x['seed']]['lower'] for x in batch],vec(batch,'tag')-vec(batch,'fast'),s=22,color=c,alpha=.63,label=label,marker=marker,edgecolors='white',linewidths=.3)
b.set_ylabel('H difference  (Droplet − classical)',labelpad=6)
b.set_xlabel('Schmidt components needed for 99% weight¹',labelpad=10)
b.legend(loc='upper left',frameon=False,fontsize=9.6,ncol=2,handletextpad=.2,columnspacing=.6)
fig.text(.033,.076,'¹ The horizontal axis shows a lower bound for a pure state split between the signal and its environment. The exact minimum is at most one higher.',color=muted,size=9.6)
fig.text(.033,.036,'The measured density can be evaluated without storing that joint state. In the right panel, points above zero favor the classical estimator.',color=muted,size=9.6)
fig.savefig('manybody_comparison.png',dpi=160)
