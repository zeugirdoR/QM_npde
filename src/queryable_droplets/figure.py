"""Static comparison from saved trials and readout sensitivity."""
import numpy as np,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import report
z=report.read()
r=json.loads(Path('readout.json').read_text())
navy='#142f47';muted='#475c70';teal='#00756a';blue='#2659a1';orange='#ae4c24';gray='#dbe5ec'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(12.8,6.4),facecolor='white')
w=fig.text
w(.04,.915,'The compact density survives a switch to classical counting',fontsize=18,weight='bold')
w(.04,.85,'An ideal collision circuit and direct counts give the same fit. Measurement noise adds error.',color=muted,fontsize=12)
w(.04,.747,'Fit plus 1,024 density queries',weight='bold',fontsize=13)
w(.04,.693,'256 paired samples  /  lower and farther left is better',color=muted,fontsize=10.2)
w(.54,.747,'Effect of the measurement budget',weight='bold',fontsize=13)
w(.54,.693,'32 matched samples  /  selection and refit both use shots',color=muted,fontsize=10.2)
a=fig.add_axes([.105,.238,.36,.39]);b=fig.add_axes([.603,.238,.355,.39])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=8);ax.grid(axis='y',color=gray,lw=.8);ax.set_axisbelow(True)
    ax.set_ylabel('Mean Hellinger distance',labelpad=8)
a.set_xlim(.24,2.99);a.set_xticks([.5,1,1.5,2,2.5,3]);a.set_ylim(.146,.174)
a.set_yticks([.15,.155,.16,.165,.17]);a.set_xlabel('Median CPU milliseconds',labelpad=12)
a.axhline(np.mean(report.val(z,'hist')),color=muted,ls=':',alpha=.65)
for k,name,c,mark,shift,align in [
 ('grid','Full-grid smoother',blue,'o',(8,5),'left'),('forest','Tree estimator',blue,'o',(9,-3),'left'),
 ('hist','Direct counts',blue,'o',(-8,11),'left'),('collision','Ideal circuit',teal,'D',(0,-19),'center'),
 ('shots','4,096 shots per split',teal,'s',(1,11),'right')]:
    x=np.median(report.val(z,k,'ms'));y=np.mean(report.val(z,k))
    a.scatter([x],[y],s=64,color=c,marker=mark,zorder=5)
    a.annotate(name,(x,y),xytext=shift,textcoords='offset points',ha=align,color=c,weight='bold',fontsize=10)
v=list(r[0]['steps']);means=[np.mean([row['steps'][n]['H'] for row in r]) for n in v]
b.set_ylim(.143,.203);b.set_yticks([.15,.16,.17,.18,.19,.20])
b.plot(range(len(v)),means,marker='o',ms=6.5,color=teal,lw=2.2)
b.set_xticks(range(len(v)),[f'{int(k):,}' for k in v],fontsize=9)
b.set_xlabel('Shots per occupied split (log scale)',labelpad=12)
for key,name,c,dy in [('hist','Ideal circuit and direct counts',navy,-12),('grid','Full-grid smoother',blue,-11)]:
    y=np.mean([row[key] for row in r])
    b.axhline(y,ls='--',color=c,lw=1.1)
    b.annotate(name,(.05,y),xytext=(0,dy),textcoords='offset points',color=c,fontsize=9)
b.annotate('0.1978',(0,means[0]),xytext=(10,-2),textcoords='offset points',color=teal,weight='bold')
b.annotate('0.1572',(5,means[-1]),xytext=(3,10),ha='right',textcoords='offset points',color=teal,weight='bold')
w(.04,.071,'CPU emulation draws counts directly from the circuit law. Device execution, routing and queue time are excluded.',color=muted,fontsize=10.7)
fig.savefig('queryable_comparison.png',dpi=145)
