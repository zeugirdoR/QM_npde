"""Paired Hellinger results and one-pulse host time."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib.pyplot as plt
from benchmark import interval
rows=json.loads(Path('stress.json').read_text())[:288]
T=json.loads(Path('pulse.json').read_text())
ink='#172E41';teal='#007A70';orange='#BB4C28';blue='#406B9C';gray='#456075';grid='#D6E2E7'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11.5})
f=plt.figure(figsize=(14.2,6.95))
f.text(.045,.923,'The cross-scale correction helps at a high shot count',fontsize=22,weight='bold')
f.text(.045,.864,'One learned interaction, with pulse strength fixed at 0.25. Every measurement contributes to the density.',fontsize=13)
f.text(.045,.771,'A    Hellinger distance relative to the classical filter',fontsize=13.3,weight='bold')
f.text(.566,.771,'B    Median time for a fit and 1,024 queries',fontsize=13.3,weight='bold')
a=f.add_axes([.15,.242,.342,.46]);b=f.add_axes([.702,.242,.23,.46])
for t in (a,b):
    for s in t.spines.values():s.set_visible(False)
    t.tick_params(length=0,pad=8)
    t.set_axisbelow(True)
    t.grid(axis='x',color=grid,lw=.85)
a.axvline(0,c=ink,lw=1.4)
names=['8,192 shots','32,768 shots','131,072 shots','Exact law']
for y,key in zip([3,2,1,0],['shot8192','shot32768','shot131072','fixed']):
    v,l,r=1.e6*interval(rows,key,'root');c=teal if v<0 else orange
    a.plot([l,r],[y,y],color=c,lw=3.1,solid_capstyle='round')
    a.scatter([v],[y],s=72,c=c,zorder=3)
    a.text(l-5 if key=='shot32768' else r+5,y,f'{v:+.1f}',ha='right' if key=='shot32768' else 'left',va='center',fontsize=11,color=c,weight='bold')
a.set(xlim=(-87,109),xticks=[-80,-40,0,40,80],ylim=(-.6,3.6),yticks=[3,2,1,0],yticklabels=names)
a.set_xlabel('Mean change in H × 1,000,000   ·   Lower is better',labelpad=12,fontsize=11)
a.text(-83,3.44,'Lower error',color=teal,fontsize=10,va='center')
a.text(6,3.44,'Higher error',color=orange,fontsize=10,va='center')
keys=['root','direct_control','exact','host']
for y,key in zip([3,2,1,0],keys):
    m=np.median([np.median(r['times'][key]) for r in T])
    c={'root':blue,'direct_control':blue,'exact':teal,'host':orange}[key]
    b.plot([1,m],[y,y],c=c,lw=3,alpha=.75)
    b.scatter(m,y,c=c,s=72,zorder=3)
    b.text(m*1.30,y,f'{m:.2f}' if m<10 else f'{m:.1f}',color=c,weight='bold',va='center',fontsize=11)
b.set(xscale='log',xlim=(1,1300),ylim=(-.6,3.6),yticks=[3,2,1,0],yticklabels=['Classical filter','Real amplitude update','Exact CPU simulation','Circuit host only'])
b.set_xticks([1,10,100,1000],labels=['1','10','100','1,000']);b.minorticks_off()
b.set_xlabel('Milliseconds   ·   Log scale',labelpad=12,fontsize=11)
f.text(.045,.101,'A    Shots per cell. Bars show paired 95% intervals across 288 new datasets. The exact law has no readout noise.',fontsize=11.2,c=gray)
f.text(.045,.054,'B    Twelve timing cases at 32,768 shots per cell. The host receives complete counts instantly. Device execution is excluded.',fontsize=11.2,c=gray)
f.savefig('preview.png' if '--preview' in sys.argv else 'cross_scale_results.png',dpi=86 if '--preview' in sys.argv else 185)
