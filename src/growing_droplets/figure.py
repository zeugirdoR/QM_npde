"""CPU benchmark and state-compression tests in separate panels."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import analyze
r=[z for z in analyze.read() if z['cohort']=='main']
ev=[z for z in json.loads(Path('replay.json').read_text()) if z['cohort']=='main']
aqua='#02776a';navy='#15344b';rust='#a84720';blue='#2457a4';muted='#475f70';grid='#d8e3e8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(12.7,6.85),facecolor='white')
fig.text(.037,.915,'More interactions modestly improved the fit and increased runtime',fontsize=17,weight='bold')
fig.text(.037,.852,'256 paired data sets across four continuous density families   /   Lower Hellinger distance is better',fontsize=11.8,color=muted)
fig.text(.037,.762,'Estimating the unknown density',weight='bold',fontsize=13.4)
fig.text(.037,.714,'Mean distance to the true density and median CPU time',color=muted)
fig.text(.535,.762,'Simulating the fitted circuit',weight='bold',fontsize=13.4)
fig.text(.535,.714,'Distance from the exact circuit output after truncating each gate',color=muted)
a=fig.add_axes([.096,.235,.375,.42]);b=fig.add_axes([.594,.235,.36,.42])
for ax in [a,b]:
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True)
a.set_xscale('log');a.set_xlim(.47,290);a.set_ylim(.14,.201);a.set_yticks([.14,.15,.16,.17,.18,.19,.20])
a.set_xticks([1,3,10,30,100,250],['1','3','10','30','100','250']);a.minorticks_off()
a.set_xlabel('Median CPU milliseconds per fit (log scale)',labelpad=12)
for k,name,c,marker,off,align in [('compact','Compact classical',blue,'o',(-4,10),'left'),('tensor','Classical tensor fit',rust,'o',(8,-5),'left'),('shallow','One round trip',muted,'o',(-8,-2),'right'),('deep','d round trips',aqua,'D',(-3,-20),'right'),('shots','d trips, finite shots',aqua,'s',(-8,-2),'right')]:
    x=np.median(analyze.vec(r,k,'ms'));y=np.mean(analyze.vec(r,k))
    a.scatter(x,y,color=c,marker=marker,s=61,zorder=5)
    a.annotate(name,(x,y),xytext=off,textcoords='offset points',ha=align,color=c,weight='bold')
caps=(2,4,8,16,32)
b.set_yscale('log');b.set_ylim(.0008,.85);b.set_xlim(-.32,4.46)
b.set_xticks(range(5),[str(x) for x in caps]);b.set_xlabel('Maximum matrix product state bond dimension',labelpad=12)
b.set_yticks([.001,.003,.01,.03,.1,.3]);b.yaxis.set_major_formatter(FuncFormatter(lambda x,i:('%g'%x)));b.minorticks_off()
for pct,c,mkr,name in ((90,rust,'s','90th percentile'),(50,aqua,'D','Median')):
    vals=[np.percentile([z['caps'][str(k)]['distance'] for z in ev],pct) for k in caps]
    b.plot(range(5),vals,color=c,marker=mkr,lw=2,ms=6,label=name)
    b.annotate('%.4f'%vals[-1],(4,vals[-1]),xytext=(7,10) if pct==90 else (-4,-15),textcoords='offset points',ha=('center' if pct==90 else 'right'),color=c,weight='bold')
b.legend(loc='lower left',frameon=False,borderpad=.2,fontsize=10)
fig.text(.037,.093,'The growing circuit uses one round trip per data dimension d. Finite shots use all 524,288 simulated outcomes per fit.',color=navy,fontsize=10.25)
fig.text(.037,.044,'The right panel tests the same learned gates. With a bond cap of 32, all 256 approximations were within 0.026 of the exact output.',color=muted,fontsize=10.25)
fig.savefig('growing_comparison.png',dpi=150)
