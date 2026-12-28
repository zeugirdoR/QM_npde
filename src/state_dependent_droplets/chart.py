"""Regenerate the two primary comparisons from recorded paired results."""
import sys,numpy as np, matplotlib.pyplot as plt
from bench import read,interval
rows=read('replication.json');T=read('tuned_runtime.json')
ink='#172E45';gray='#496071';teal='#067767';orange='#B84D24';blue='#355E90';grid='#D9E3E8'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11.6})
fig=plt.figure(figsize=(14.8,7.3))
fig.text(.04,.92,'A small advantage over the blend disappears against the initial gradient',size=18.7,weight='bold')
fig.text(.04,.864,'Two coherent updates on 576 new multivariate datasets. Lower Hellinger distance and shorter runtime are better.',fontsize=12)
fig.text(.04,.769,'A    Hellinger difference with 95% intervals',fontsize=14,weight='bold')
fig.text(.566,.769,'B    Median time to fit and answer 1,024 queries',fontsize=13.4,weight='bold')
a=fig.add_axes([.221,.238,.292,.45]);b=fig.add_axes([.733,.238,.219,.45])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=8);ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.95)
a.axvline(0,color=ink,lw=1.4)
a.set(xlim=(-62,70),ylim=(-.55,4.65),xticks=[-60,-40,-20,0,20,40,60],yticks=[4,3,2,1,0],yticklabels=['Against root blend','Against initial gradient','Against frozen circuit','32,768 shots vs gradient','131,072 shots vs gradient'])
a.text(-60,4.42,'Favors circuit',fontsize=10.5,color=teal)
a.text(6,4.42,'Favors control',fontsize=10.5,color=orange)
for y,k,c in zip([4,3,2,1,0],['blend','tangent','frozen','tangent','tangent'],[teal,blue,blue,orange,orange]):
    key='live' if y>=2 else ('shot32768' if y==1 else 'shot131072')
    v,lo,hi=interval(rows,key,k)*1.e6
    a.plot([lo,hi],[y,y],c=c,lw=3);a.scatter(v,y,s=64,color=c,zorder=3)
    a.text(lo-3 if y==4 else hi+3,y,f'{v:+.1f}',ha='right' if y==4 else 'left',va='center',size=11.4,weight='bold',color=c)
a.set_xlabel('Circuit minus control in millionths of H',labelpad=13)
b.set(xlim=(0,83),ylim=(-.55,4.65),xticks=[0,20,40,60,80],yticks=[4,3,2,1,0],yticklabels=['Root blend','Initial gradient','Frozen circuit on CPU','Circuit host only','Refreshed circuit on CPU'])
for y,k,c in zip([4,3,2,1,0],['blend','tangent','frozen','host','live'],[teal,teal,blue,orange,blue]):
    value=np.median([np.median(r['times'][k]) for r in T])
    b.plot([0,value],[y,y],color=c,lw=3);b.scatter(value,y,s=64,color=c,zorder=3)
    b.text(value+3,y,f'{value:.2f}',ha='left',va='center',size=11.4,color=c,weight='bold')
b.set_xlabel('Milliseconds',labelpad=13)
fig.text(.04,.107,'A    The first three comparisons use exact probabilities. Shot budgets are per cell. All outcomes count.',fontsize=11.45,c=gray)
fig.text(.04,.055,'B    Twelve timing cases. The circuit host builds a reusable gate program and receives counts instantly. No hardware ran.',fontsize=11.45,c=gray)
fig.savefig('preview.png' if '--preview' in sys.argv else 'state_results.png',dpi=87 if '--preview' in sys.argv else 180)
