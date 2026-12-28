import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import report
import numpy as np
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#122c40',
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':'#496172',
                     'ytick.color':'#1c384d','xtick.major.size':0,'ytick.major.size':0})
z=report.read()
y=json.loads(Path('demo/outcomes.json').read_text())
a=np.array(y['probabilities'])
ink='#122c40';teal='#087970';rust='#b34824';blue='#396382';light='#dce6ec'
fig=plt.figure(figsize=(13,6.25),facecolor='white')
ax=fig.add_axes([.119,.260,.295,.452])
bx=fig.add_axes([.649,.260,.298,.452])
fig.text(.037,.90,'Interference changes the estimate. Does it improve accuracy?',fontsize=20,weight='bold')
fig.text(.037,.833,'Ideal circuit simulation   /   All outcomes retained   /   Hellinger distance H, lower is better',color='#405f70',fontsize=12.5)
fig.text(.037,.753,'A    Probability in two pairs of cells',fontsize=13,weight='bold')
fig.text(.51,.753,'B    Mean error over 256 paired data sets',fontsize=13,weight='bold')
ax.set_xlim(0,.105);ax.set_ylim(-.65,1.75);ax.set_xticks(np.arange(0,.101,.025));ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
ax.set_yticks([1.25,.12],['Near pair','Far pair'])
ax.grid(axis='x',color=light,lw=.8);ax.tick_params(pad=7)
for h,idx,col,lbl in [(1.25,[1,2],blue,'near'),(.12,[5,6],rust,'far')]:
    p=a[idx].sum()
    ax.barh(h,p,height=.36,color=col)
    ax.text(p+.002,h,f'{100*p:.2f}%',va='center',color=col,weight='bold')
    ax.text(0,h-.36,f"{y[lbl]:,} of {y['total']:,} simulated shots",va='center',fontsize=10.5,color='#385769')
bx.set_xlim(.14,.188);bx.set_xticks([.14,.15,.16,.17,.18]);bx.grid(axis='x',color=light,lw=.8);bx.set_ylim(-.60,5.60);bx.tick_params(pad=7)
rows=[('grid','Classical grid selector',teal),('wiener','Classical Wiener',teal),('tuned','Tuned Droplet',rust),('fixed','Fixed Droplet',rust),('heat','Prior heat smoother',blue),('shots','Droplet, 65,536 shots',rust)]
bx.set_yticks(range(5,-1,-1),[r[1] for r in rows])
for h,(k,name,color) in enumerate(rows[::-1]):
    val=report.val(z,k).mean()
    bx.plot([.14,val],[h,h],color=color,alpha=.38,lw=2.5)
    bx.plot(val,h,'o',color=color,markersize=9)
    bx.text(val+.0018,h,f'{val:.4f}',va='center',color=color,weight='bold',fontsize=10.5)
fig.text(.037,.123,'Every occupied-center heat mixture gives the near pair at',fontsize=11)
fig.text(.037,.078,'least as much mass as the far pair. The circuit reverses it.',fontsize=11)
fig.text(.51,.123,'The classical Fourier calculation reproduces both Droplet',fontsize=11)
fig.text(.51,.078,'laws exactly. The shot estimate adds sampling error.',fontsize=11)
fig.savefig('comparison.png',dpi=160)
