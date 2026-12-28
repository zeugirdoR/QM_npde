from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from report import interval
blue='#23578a';green='#087263';orange='#b4472b';ink='#142f42';mute='#486273';light='#d9e3e8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':mute,'xtick.color':mute,'ytick.color':mute,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.85),gridspec_kw={'width_ratios':[1.08,1]})
fig.subplots_adjust(left=.155,right=.965,wspace=.285,top=.714,bottom=.25)
fig.text(.029,.915,'Interference improves on dephasing, but classical pooling does better',weight='bold',size=17.6)
fig.text(.03,.853,'256 paired density fits   /   4,096 shots per occupied split   /   Ideal gate simulation with all outcomes retained',size=11.2,color=mute)
z=json.loads(Path('followup.json').read_text())
a.set_title('Hellinger difference for the 10-qubit circuit',loc='left',weight='bold',size=11.5,pad=18)
labels=['Dephased probe','Product features','Direct counts','Classical pooling']
for i,key in enumerate(['dephase4096','product4096','hist','angle']):
    d,lo,hi=np.array(interval(z,'shots',key))*1000
    color=green if hi<0 else orange if lo>0 else blue
    a.errorbar(d,3-i,xerr=[[d-lo],[hi-d]],fmt='o',color=color,lw=2.1,capsize=5,ms=7.5,zorder=4)
    a.text(d,3-i+.24,f'{d:+.3f}',color=color,ha='center',fontsize=9.8,weight='bold')
a.axvline(0,color=mute,lw=1.15)
a.set(yticks=[3,2,1,0],yticklabels=labels,ylim=(-.45,3.6),xlim=(-.47,1.19))
a.set_xticks([-.4,0,.4,.8,1.1])
a.set_xlabel('1,000 × (circuit H − comparator H)')
a.grid(axis='x',color=light,lw=.7)
w=json.loads(Path('depth/bernstein.json').read_text())
v=np.array([r['upper16'] for r in w if r['method']=='diag' and r['depth']==r['width']])
b.set_title('How much does interference change the output?',loc='left',weight='bold',size=11.5,pad=18)
x=np.arange(4)
b.plot(x,v,'o-',c=blue,ms=7.5,lw=2.2)
for j,y in enumerate(v):b.text(j+(.14 if j in (1,2) else 0),y*1.4,f'{y:.6f}',color=blue,ha='center',weight='bold',size=9.2)
b.set_yscale('log');b.set_ylim(.00012,.055);b.set_xlim(-.33,3.36)
b.set_yticks([.0002,.001,.005,.02],['0.0002','0.001','0.005','0.02']);b.minorticks_off()
b.set_xticks(x,['4','8','12','16'])
b.set_xlabel('Qubits per feature register and number of layers')
b.grid(axis='y',color=light,lw=.7)
b.set_ylabel('Bound on change in split probability')
for ax in [a,b]:
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=7);ax.xaxis.labelpad=11
fig.text(.029,.091,'Left   Negative values favor the circuit. Bars show paired 95% intervals. The first two comparisons use equal shot budgets.',size=9.7,color=mute)
fig.text(.029,.046,'Right   Each bound covers all local and reference probabilities at 16 visits. This scaling test sets register width equal to depth.',size=9.7,color=mute)
plt.savefig('comparison.png',dpi=135,facecolor='white')
