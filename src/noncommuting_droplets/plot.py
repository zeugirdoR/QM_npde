"""Paired study and order-sensitive witness."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, study as sc
rows=sc.read('results.json');ex=sc.read('example.json')
ink='#142f49';grey='#465f71';teal='#007968';orange='#b6501f';blue='#365f98'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':11,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':ink})
f=plt.figure(figsize=(13.5,6.3),facecolor='white')
f.text(.036,.93,'Does pulse order improve the estimate?',size=21.5,weight='bold')
f.text(.037,.869,'The coherent filter improved on its input overall. Its advantage over the dephased filter was inconclusive.',size=12,color=grey)
f.text(.037,.772,'1    Coherent filter versus its input',size=14,weight='bold')
f.text(.571,.772,'2    Effects of interference and order',size=14,weight='bold')
a=f.add_axes([.148,.248,.362,.458]);b=f.add_axes([.722,.248,.236,.458])
def line(ax,y,z):
    m,l,h=z*1.e6;col=teal if h<0 else orange if l>0 else grey
    ax.plot([l,h],[y,y],c=col,lw=2.7,solid_capstyle='round')
    ax.scatter([m],[y],s=75,c=col,edgecolors='white',zorder=4)
for j,(name,lab) in enumerate(zip(['curve','chain','mixture','joint','blocks','bend',None],['Curved ridge','Chain','Beta mixture','Six-way mode','Blocks','Bent chain','Overall'])):
    z=[r for r in rows if r['case']==name or name is None]
    line(a,6-j,sc.interval(z,'coherent','gradient'))
a.set_yticks(list(range(6,-1,-1)),['Curved ridge','Chain','Beta mixture','Six-way mode','Blocks','Bent chain','Overall'])
a.get_yticklabels()[-1].set_weight('bold');a.set_ylim(-.65,6.65);a.set_xlim(-640,435)
a.axhline(.5,c='#bbc9ce',lw=.8)
alt=sc.read('order_effect.json')
for i,(z,x,y) in enumerate([(rows,'coherent','dephased'),(rows,'coherent','reverse'),(alt,'main','symmetric'),(alt,'paired_order','paired_deph_order')]):
    line(b,3-i,sc.interval(z,x,y))
b.set_ylim(-.55,3.55);b.set_xlim(-3.5,1.35);b.set_yticks([3,2,1,0],['Coherent minus\ndephased','Forward minus\nreverse','Forward minus\nrandom order','Order effect minus\ndephased order effect'])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#d7e0e6',linewidth=.75)
    ax.tick_params(length=0,pad=7)
    ax.axvline(0,c='#81919d',lw=1.1);ax.set_xlabel('Difference in mean Hellinger distance  ×  10⁶',labelpad=10,fontsize=10.3)
f.text(.037,.095,'A negative difference favors the first method. All four intervals on the right include zero.',weight='bold',size=11.35)
f.text(.037,.042,'Results from 576 independent datasets. Bars show nominal paired 95% intervals. The panels use different scales. All circuit results are ideal simulations.',size=10.3,color=grey)
plt.savefig('noncommuting_results.png',dpi=180);plt.savefig('preview.png',dpi=88)
