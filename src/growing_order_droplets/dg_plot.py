"""Render the controlled order experiment and weak-signal failure."""
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from dg_test import avg,order
navy='#152f45';teal='#00776b';orange='#b04c22';slate='#4e647a';grid='#dce6ed';blue='#24659d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':slate,'ytick.color':slate,'text.color':navy,'axes.labelcolor':slate,'axes.titlecolor':navy})
db=json.loads(Path('dg_results.json').read_text())
ds=[6,9,12,15];x=np.arange(4)
def group(a,d):
    return [r for r in db if r.get('a')==a and r['d']==d and r['n']==256]
fig=plt.figure(figsize=(12.8,5.6))
fig.text(.045,.91,'The circuit learns a growing correlation. Classical parity matches it.',fontsize=17.3,weight='bold')
fig.text(.045,.842,'Hidden binary interactions with 256 observations per fit. Each point or bar summarizes 64 fresh datasets.',color=slate,fontsize=11)
a=fig.add_axes([.087,.225,.389,.435]);b=fig.add_axes([.594,.225,.360,.435])
for ax in (a,b):
    ax.set_xticks(x,[f'{d}  /  {order(d)}' for d in ds]);ax.set_xlim(-.39,3.39)
    ax.grid(axis='y',color=grid);ax.set_axisbelow(True);ax.tick_params(axis='both',length=0,pad=6)
    ax.set_xlabel('Dimensions  /  first response order',labelpad=9)
a.set_title('Strong correlation  ·  |a| = 0.8',weight='bold',loc='left',pad=24,fontsize=13)
b.set_title('Weak correlation  ·  |a| = 0.2',weight='bold',loc='left',pad=24,fontsize=13)
a.text(0,1.055,'Mean Hellinger distance, lower is better',color=slate,transform=a.transAxes)
b.text(0,1.055,'Correctly identified subsets',color=slate,transform=b.transAxes)
a.set_ylim(-.006,.365);a.set_yticks([0,.1,.2,.3])
for name,label,col,style,marker in [('dephased','Dephased and best degree below r',slate,'--',None),('v98','98% visibility at each step',orange,'-','s'),('chain','Ideal chain and exact classical fit',teal,'-','o')]:
    y=[avg(group(.8,d),name) for d in ds]
    a.plot(x,y,ls=style,label=label,lw=2.1,color=col,marker=marker,ms=6)
a.legend(loc='center left',bbox_to_anchor=(.03,.56),fontsize=10,frameon=False,labelcolor=navy,handlelength=2.2)
y=np.array([sum(r['hit'] for r in group(.2,d)) for d in ds])
b.set_ylim(0,64);b.set_yticks([0,16,32,48,64],['0%','25%','50%','75%','100%'])
b.bar(x,y,width=.56,color=blue)
for i,h in enumerate(y):b.text(i,h+2,f'{h} / 64',ha='center',fontsize=10.5,weight='bold')
b.text(.04,.85,'With 4,096 observations, all 64 subsets\nwere recovered at every dimension.',color=slate,fontsize=10.1,transform=b.transAxes,va='top',linespacing=1.45)
fig.text(.045,.041,'The search uses the first half of the rows. The circuit estimates one parity from the second half. All measurement outcomes count.',color=slate,fontsize=10)
fig.savefig('growing_order_droplets.png',dpi=185)
