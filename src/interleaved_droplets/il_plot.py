"""Marginal motion in one frozen example and predictive effects in both cohorts."""
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import study
navy='#172d44';teal='#007a6d';orange='#ba4e25';gray='#4a6376';light='#dee8ed'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.labelcolor':gray,'axes.titlecolor':navy})
fig=plt.figure(figsize=(12.5,5.5),facecolor='white')
fig.text(.05,.91,'Both Droplets change, but predictive accuracy barely moves',fontsize=18.6,weight='bold')
fig.text(.05,.849,'The first panel tracks one fitted example. The second tests the added sweeps on independent datasets.',color=gray,fontsize=11)
ax=fig.add_axes([.081,.212,.343,.458]);bx=fig.add_axes([.645,.212,.312,.458])
lines=Path('il_structure.txt').read_text().split('fitted curve m 8 angles (0.12, 0.12)')[1].strip().splitlines()[1:9]
vals=np.vstack([np.zeros(3),np.array([[float(x) for x in l.split()[4:7]] for l in lines])])
ax.set_axisbelow(True);ax.grid(axis='y',color=light)
for i,(col,label,marker) in enumerate([(teal,'A marginal','o'),(orange,'B marginal','s'),(gray,'Old sampler error','^')]):
    ax.plot(np.arange(9)/2,100*vals[:,i],marker=marker,label=label,lw=2,ms=5,color=col)
ax.set_title('Total variation from the starting law',fontsize=13,pad=25,loc='left',weight='bold')
ax.text(0,1.065,'Illustrative rotation of 0.12 rad per sweep, 256 cells',color=gray,transform=ax.transAxes,fontsize=9.5)
ax.set_ylim(-.3,13);ax.set_yticks([0,3,6,9,12],['0%','3%','6%','9%','12%']);ax.set_xticks(range(5));ax.set_xlabel('Cycles (two sweeps per cycle)',labelpad=8)
ax.legend(loc='upper left',frameon=False,fontsize=9,labelcolor=navy,handletextpad=.6)
bx.set_title('Does adding the sweeps help?',fontsize=13,pad=25,loc='left',weight='bold')
bx.text(0,1.065,'Change in Hellinger distance, in millionths',color=gray,transform=bx.transAxes,fontsize=9.5)
bx.axvline(0,c=navy,lw=1.1);bx.set_axisbelow(True);bx.grid(axis='x',color=light,lw=.7)
mains=[study.read('il_main.json'),study.read('il_rep.json')]
for i,(stress,label) in enumerate([(False,'Ordinary'),(True,'Higher-order')]):
    for j,rows in enumerate(mains):
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        mu,lo,hi=1.e6*study.interval(w,'net','off')
        bx.errorbar(mu,3-i*2-j,xerr=[[mu-lo],[hi-mu]],fmt=['o','s'][j],color=[teal,orange][j],ms=6,lw=2,capsize=3.5)
bx.set_ylim(-.65,3.65);bx.set_yticks([3,2,1,0],['Ordinary · main','Ordinary · repeat','Higher-order · main','Higher-order · repeat'])
bx.set_xlim(-1,3.4);bx.set_xticks([-1,0,1,2,3])
bx.set_xlabel('Fitted interleaving minus no new sweeps',labelpad=8)
for a in [ax,bx]:a.tick_params(axis='both',length=0,pad=5)
fig.text(.05,.053,'The gray line measures A error when reusing the initial B weights.',color=gray,fontsize=9.5)
fig.text(.544,.053,'Paired 95% intervals. Negative values favor interleaving.',color=gray,fontsize=9.5)
fig.savefig('interleaved_droplets.png',dpi=185)
