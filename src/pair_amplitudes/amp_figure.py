"""Reproduce the comparison in the research note."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,study
rows=study.read('amp_results.json')
ink='#19354a';grey='#4c6476';teal='#00796a';rust='#b24724';light='#f1f5f7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
fig=plt.figure(figsize=(13.4,6.1),facecolor='white')
fig.text(.033,.923,'First-order pair interference changes the density. Does it help?',fontsize=19.5,weight='bold')
fig.text(.033,.855,'Mean Hellinger loss of the coherent circuit minus the comparison. Negative values favor the circuit.',fontsize=12,color=grey)
keys=['ind','previous','matched','deph','dual','quad']
labels=['Same one-site means','Previous network','Matched dephased','Tuned dephased','Classical dual shrinkage','Classical quadratic']
for stress,left,scale,limits,ticks,title,unit in [
    (False,.235,1e6,(-154,151),[-150,-75,0,75,150],'Six density families  ·  576 fits','Difference in H  (× 10⁻⁶)'),
    (True,.63,1e3,(-3.35,2.85),[-3,-2,-1,0,1,2],'High-order stress tests  ·  192 fits','Difference in H  (× 10⁻³)')]:
    w=[r for r in rows if r['case'].startswith('sign')==stress]
    a=fig.add_axes([left,.245,.337,.485])
    a.set_xlim(*limits);a.set_xticks(ticks);a.set_ylim(len(keys)-.5,-.5)
    a.set_title(title,loc='left',fontsize=13,pad=15,weight='bold')
    a.set_xlabel(unit,labelpad=8);a.set_yticks([]);a.tick_params(axis='x',length=0,pad=5)
    for i in [0,2,4]:a.axhspan(i-.5,i+.5,color=light,zorder=-5,lw=0)
    a.grid(axis='x',color='#dde6e9',lw=.8);a.axvline(0,color=ink,lw=1.15)
    for i,(k,label) in enumerate(zip(keys,labels)):
        m,lo,hi=scale*study.interval(w,'net',k)
        color=teal if hi<0 else rust if lo>0 else grey
        if not stress:a.text(-.045,i,label,ha='right',va='center',transform=a.get_yaxis_transform(),fontsize=11.4)
        a.errorbar(m,i,xerr=np.array([[m-lo],[hi-m]]),fmt='o',color=color,ms=6,capsize=3.5,elinewidth=2,capthick=1.5)
        t=f'{m:+.3f}' if stress else f'{m:+.2f}'
        ha='right' if (stress and k in ('ind','matched','deph','previous')) or (not stress and k in ('ind','quad','dual')) else 'left'
        a.annotate(t,(lo if ha=='right' else hi,i),xytext=(-9 if ha=='right' else 9,0),textcoords='offset points',ha=ha,va='center',color=color,fontsize=10.3,weight='bold',bbox=dict(fc=light if i%2==0 else 'white',ec='none',pad=1.15))
fig.text(.033,.065,'Bars show nominal paired 95% intervals. Scales differ. The first row replaces the joint sign law with independent signs.',color=grey,fontsize=11)
fig.savefig('pair_amplitudes.png',dpi=150)
