"""A paired comparison of the two estimators. Dispersion is across training sets."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from analyze import paired,load
a,b=load();rows=paired(a+b)
navy='#162F43';gray='#465D6E';green='#047764';red='#B14421';pale='#EEF4F7'
labels={'curve':'2D curved ridge','chain':'4D chain','mixture':'4D mixture','joint':'6D interaction','pooled':'All settings'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray})
fig=plt.figure(figsize=(12.2,6.95),facecolor='white')
fig.text(.027,.921,'The accuracy gain depends on the density',fontsize=21,fontweight='bold')
fig.text(.028,.868,'Collective Droplets and a classical estimator that smooths probabilities directly, tested on the same 768 data sets.',size=11.5,color=gray)
ax=fig.add_axes([.315,.208,.514,.552])
ax.set_xlim(-.0103,.0103);ax.set_ylim(8.6,-.65)
ax.set_xticks(np.linspace(-.01,.01,5));ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:'0' if abs(v)<.000001 else f'{v:+.3f}'.replace('-','−')))
ax.grid(axis='x',color='#d9e3ea',lw=.85);ax.set_axisbelow(True)
ax.set_yticks([]);ax.tick_params(length=0,pad=6)
for s in ax.spines.values():s.set_visible(False)
ax.axvline(0,color=navy,lw=1.3,zorder=1)
def ypos(i):return ax.transData.transform((0,i))[1]/fig.bbox.height
for i in [0,4,8]:
    top=ypos(i-.49);bottom=ypos(i+.49 if i==8 else i+1.49)
    fig.add_artist(plt.Rectangle((.021,bottom),.954,top-bottom,facecolor=pale if i<8 else '#e5edf2',transform=fig.transFigure,zorder=-3))
ax.patch.set_alpha(0)
for i,r in enumerate(rows):
    col=navy if i==8 else (red if r['diff']>0 else green)
    ax.errorbar(r['diff'],i,xerr=r['half'],fmt='D' if i==8 else 'o',color=col,capsize=3,lw=1.8,ms=6.2 if i<8 else 7.2,zorder=4)
    if i%2==0:fig.text(.031,ypos(i+.5 if i<8 else i),labels[r['law']],ha='left',va='center',fontweight='bold',size=11)
    fig.text(.286,ypos(i),f"{r['N']:,}" if i<8 else 'Both',ha='right',va='center',color=gray)
    fig.text(.905,ypos(i),f"{r['wins']} / {r['n']}",ha='center',va='center',fontweight='bold' if i in [5,8] else 'normal',color=col)
fig.text(.031,.776,'DENSITY',size=9.2,color=gray,weight='bold')
fig.text(.286,.776,'ROWS',size=9.2,color=gray,weight='bold',ha='right')
fig.text(.332,.776,'←  Lower H for Droplets',weight='bold',color=green,size=10.6)
fig.text(.818,.776,'Lower H for direct estimator  →',weight='bold',color=red,size=10.6,ha='right')
fig.text(.905,.776,'DROPLET WINS',size=9.2,color=gray,weight='bold',ha='center')
ax.set_xlabel('Mean paired Hellinger difference  (Droplet − direct)',labelpad=9)
fig.text(.028,.067,'Dots show average differences. Whiskers show nominal 95% paired intervals. Each row combines 32 main trials and 64 independent repeats.',size=9.5,color=gray)
fig.text(.028,.032,'The overall difference was +0.00020, with a 95% interval from −0.00023 to +0.00063. Both methods used ordinary observations.',size=9.5,color=gray)
fig.savefig('collective_comparison.png',dpi=165)
