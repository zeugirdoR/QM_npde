"""Create paired Hellinger intervals from the primary records."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import study
rows=study.read('read_results.json')
keys=['single','previous','matched','deph','prod','dual','quad']
labels=['Same one-site means','Previous hub','Matched dephased','Tuned dephased','Product approximation','Classical dual shrinkage','Classical quadratic']
ink='#142e41';grey='#526878';teal='#00756c';rust='#a24323'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
fig=plt.figure(figsize=(13.3,6.35),facecolor='white')
fig.text(.03,.925,'Does reading every Droplet improve the density estimate?',fontsize=20,weight='bold')
fig.text(.03,.86,'Mean Hellinger distance of the coherent network minus each comparison. Negative values favor the network.',fontsize=12,color=grey)
for stress,left,scale,limits,ticks,title,unit in [
    (False,.24,1e6,(-77,150),[-50,0,50,100,150],'Six density families  ·  576 fits','Difference in H  (× 10⁻⁶)'),
    (True,.634,1e3,(-3.05,1.85),[-3,-2,-1,0,1],'High-order stress tests  ·  192 fits','Difference in H  (× 10⁻³)')]:
    w=[r for r in rows if r['case'].startswith('sign')==stress]
    a=fig.add_axes([left,.235,.337,.50])
    a.set_xlim(*limits);a.set_xticks(ticks);a.set_ylim(6.55,-.55)
    a.set_title(title,loc='left',fontsize=13,pad=15,weight='bold')
    a.set_xlabel(unit,labelpad=8);a.set_yticks([]);a.tick_params(axis='x',length=0,pad=5)
    for i in [0,2,4,6]:a.axhspan(i-.5,i+.5,color='#f2f6f8',zorder=-5,lw=0)
    a.grid(axis='x',color='#dde6e9',lw=.8);a.axvline(0,color=ink,lw=1.15)
    for i,(k,label) in enumerate(zip(keys,labels)):
        m,lo,hi=scale*study.interval(w,'net',k)
        color=teal if hi<0 else rust if lo>0 else grey
        if not stress:a.text(-.045,i,label,ha='right',va='center',transform=a.get_yaxis_transform(),fontsize=11.4)
        a.errorbar(m,i,xerr=np.array([[m-lo],[hi-m]]),fmt='o',color=color,ms=6,capsize=3.5,elinewidth=2,capthick=1.5)
        t=f'{m:+.3f}' if stress else f'{m:+.2f}'
        ha='right' if (k=='quad' and not stress) or (stress and k in ('previous','prod','matched')) else 'left'
        a.annotate(t,(lo if ha=='right' else hi,i),xytext=(-9 if ha=='right' else 9,0),textcoords='offset points',ha=ha,va='center',color=color,fontsize=10.4,weight='bold',bbox=dict(fc='#f2f6f8' if i%2==0 else 'white',ec='none',pad=1.2))
fig.text(.03,.068,'Bars show nominal 95% paired intervals. The two scales differ. The one-site control retains the exact coherent means.',color=grey,fontsize=11)
fig.savefig('readable_droplets.png',dpi=166)
