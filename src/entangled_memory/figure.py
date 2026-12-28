from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import report
data=json.loads(Path('confirm.json').read_text())
cases=json.loads(Path('strong/strong.json').read_text())['rows']
K=np.arange(6,17,2)
ranks=[np.median([r['rank99'] for r in cases if r['K']==k]) for k in K]
errors=[np.mean([abs(r['q']-.5) for r in cases if r['K']==k]) for k in K]
navy='#17344c';muted='#435f71';teal='#037669';blue='#2c5ea5';red='#ad4423';gray='#d6e2eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':navy,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(13.2,6.9),facecolor='white');t=fig.text
t(.04,.92,'Entanglement can grow while the prediction loses its signal',weight='bold',fontsize=18)
t(.04,.86,'Two tests separate density estimation from the cost of representing the quantum state.',color=muted,fontsize=12)
t(.04,.768,'Calibrated collective memory',weight='bold',fontsize=13.4)
t(.04,.72,'128 data sets  /  fit plus 1,024 queries  /  lower is better',color=muted,fontsize=10.1)
t(.545,.768,'Strong, unequal interactions',weight='bold',fontsize=13.4)
t(.545,.72,'48 streams of 64 bits  /  true probabilities of 0.2 and 0.8',color=muted,fontsize=10.1)
a=fig.add_axes([.108,.24,.37,.412]);b=fig.add_axes([.65,.485,.29,.16]);c=fig.add_axes([.65,.24,.29,.16])
for ax in (a,b,c):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7);ax.grid(axis='y',color=gray,lw=.85);ax.set_axisbelow(True)
a.set_xscale('log');a.set_xlim(.32,17);a.set_xticks([.5,1,2,4,8,16],['0.5','1','2','4','8','16'])
a.set_ylim(.146,.174);a.set_yticks([.150,.155,.160,.165,.170]);a.minorticks_off()
a.set_xlabel('Median CPU milliseconds (log scale)',labelpad=11);a.set_ylabel('Mean Hellinger distance',labelpad=7)
for k,lab,col,marker,shift,ha in [('grid','Full-grid smoother',blue,'o',(8,5),'left'),('hist','Local counts',blue,'o',(-8,-20),'left'),
  ('forest','Classical tree',blue,'o',(9,-4),'left'),('cal_shots','Droplets, 4,096 shots per split',teal,'s',(-6,14),'right')]:
    x=np.median(report.val(data,k,'ms'));y=np.mean(report.val(data,k))
    a.scatter(x,y,s=58,c=col,marker=marker,zorder=5,edgecolors='white',linewidth=.8)
    a.annotate(lab,(x,y),xytext=shift,textcoords='offset points',ha=ha,color=col,fontsize=10,weight='bold')
for ax in (b,c):
    ax.set_xticks(K);ax.set_xlim(5.7,17.2)
    ax.set_yscale('log');ax.minorticks_off()
b.set_xticklabels([])
b.set_ylim(5,280);b.set_yticks([8,32,128],['8','32','128']);b.plot(K,ranks,'o-',color=red,lw=2)
b.annotate('198',(16,ranks[-1]),xytext=(6,-3),textcoords='offset points',color=red,weight='bold')
c.set_ylim(.00022,.031);c.set_yticks([.0004,.002,.01],['.0004','.002','.01']);c.plot(K,errors,'o-',color=teal,lw=2)
c.annotate('0.00036',(16,errors[-1]),xytext=(12,20),ha='right',textcoords='offset points',color=teal,weight='bold')
c.set_xlabel('Memory qubits',labelpad=11)
t(.545,.557,'Central\nrank¹',color=red,fontsize=10.7,weight='bold',va='center')
t(.545,.323,'Constant\nforecast\nerror²',color=teal,fontsize=10.7,weight='bold',va='center')
t(.04,.081,'¹ Median rank needed for 99% squared overlap at the middle cut.   ² Mean absolute gap between 0.5 and the circuit forecast.',fontsize=10.1,color=muted)
t(.04,.035,'The two right-hand vertical axes are logarithmic. Times on the left are for CPU simulation and classical estimation.',fontsize=10.1,color=muted)
fig.savefig('entangled_memory.png',dpi=138)
