import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np,json
from pathlib import Path
import report
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#162f45',
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':'#475e72',
                     'ytick.color':'#22384c','xtick.major.size':0,'ytick.major.size':0})
a=report.read()
y=json.loads(Path('demo/verify.json').read_text())['examples'][1]
repeated=json.loads(Path('repeat.json').read_text())
stress=json.loads(Path('stress.json').read_text())
mean=lambda z,k:np.mean([r['stats'][k] for r in z])
ink='#162f45';teal='#087970';red='#b2452b';blue='#2a5f94';light='#dce6ec'
fig=plt.figure(figsize=(13,6.0),facecolor='white')
ax=fig.add_axes([.075,.29,.374,.412])
bx=fig.add_axes([.572,.29,.38,.412])
fig.text(.038,.893,'Pulse order changes the density. More rounds do not close the gap.',fontsize=18.2,weight='bold')
fig.text(.038,.823,'Ideal circuits   /   No discarded measurements   /   Continuous Hellinger distance H, lower is better',color='#405f70',fontsize=12)
fig.text(.038,.741,'A    Mass on the three occupied cells',fontsize=13,weight='bold')
fig.text(.524,.741,'B    Mean H across 256 paired data sets',fontsize=13,weight='bold')
ax.set_ylim(0,.87);ax.set_xlim(-.8,1.8);ax.set_yticks(np.arange(0,1.,.2));ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_xticks([0,1],['Exchange first','Scattering first'])
ax.grid(axis='y',color=light,lw=.8);ax.tick_params(pad=7)
for i,(k,color) in enumerate([('ES',blue),('SE',red)]):
    val=y['occupied_'+k];ax.bar(i,val,width=.78,color=color)
    ax.text(i,val+.031,f'{val*100:.2f}%',ha='center',va='bottom',weight='bold',color=color,fontsize=12)
    ax.text(i,.079,f"{y['hits_'+k]:,} / 4,096\nshots",color='white',ha='center',va='bottom',fontsize=11)
bx.set_xlim(-.22,2.35);bx.set_ylim(.138,.249)
bx.set_xticks([0,1,2],['1 round','9 rounds','33 rounds']);bx.set_yticks([.14,.16,.18,.20,.22,.24])
bx.tick_params(pad=7);bx.grid(axis='y',lw=.8,color=light)
baseline=report.val(a,'grid').mean()
bx.axhline(baseline,color=teal,ls='--',lw=1.8)
bx.text(1.1,baseline-.006,'Classical grid selector   %.4f'%baseline,color=teal,ha='center',fontsize=10.5,weight='bold')
for Y,color,dy in [([mean(repeated,'fit_'+str(k)) for k in (1,9,33)],blue,-.009),([mean(stress,'plus')]+[mean(repeated,'strong_'+str(k)) for k in (9,33)],red,.006)]:
    bx.plot([0,1,2],Y,'o-',color=color,linewidth=2.25,markersize=7.5)
    for i,val in enumerate(Y):bx.text(i,val+dy,f'{val:.4f}',color=color,ha='center',fontsize=10.5,weight='bold')
bx.text(1.03,.184,'Fitted scattering angle',color=blue,weight='bold',fontsize=10.5,ha='center')
bx.text(.05,.221,'Fixed π/4',color=red,weight='bold',fontsize=10.5)
fig.text(.038,.132,'The 24-qubit simulation used the same data and angles in',fontsize=11)
fig.text(.038,.082,'both orders. Bars show exact probabilities, labels show draws.',fontsize=11)
fig.text(.524,.132,'Each round reuses both registers. The classical calculation',fontsize=11)
fig.text(.524,.082,'reproduces the output at every tested depth.',fontsize=11)
fig.savefig('comparison.png',dpi=140)
