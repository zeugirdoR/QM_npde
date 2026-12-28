"""Plot paired sign controls, using no truth values for training."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,study
rows=study.read('s_results.json')
ink='#152f43';grey='#506678';teal='#007669';rust='#ae4522';light='#f1f5f7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
fig=plt.figure(figsize=(13.4,6.35),facecolor='white')
fig.text(.032,.926,'Does choosing the sign improve density estimation?',fontsize=18,weight='bold')
fig.text(.032,.86,'Mean Hellinger loss of the signed circuit minus each control. Negative values favor the signed circuit.',fontsize=12,color=grey)
keys=['reverse','unsigned','matched','deph','null','tan_match','root_match']
labels=['Reversed signs','All positive angles','Matched dephasing','Tuned dephasing','No interactions','Classical tangent state','Classical root update']
for stress,left,limits,ticks,title in [
    (False,.228,(-20,15),[-20,-10,0,10],'Six density families  ·  576 fits'),
    (True,.627,(-325,45),[-300,-200,-100,0],'High-order stress tests  ·  192 fits')]:
    w=[r for r in rows if r['case'].startswith('sign')==stress]
    a=fig.add_axes([left,.237,.337,.495])
    a.set_xlim(*limits);a.set_xticks(ticks);a.set_ylim(len(keys)-.5,-.5)
    a.set_title(title,loc='left',fontsize=13,pad=15,weight='bold')
    a.set_xlabel('Difference in H  (× 10⁻⁶)',labelpad=8);a.set_yticks([]);a.tick_params(axis='x',length=0,pad=5)
    for i in [0,2,4,6]:a.axhspan(i-.5,i+.5,color=light,zorder=-5,lw=0)
    a.grid(axis='x',color='#dde6e9',lw=.8);a.axvline(0,color=ink,lw=1.15)
    for i,(k,label) in enumerate(zip(keys,labels)):
        m,lo,hi=1.e6*study.interval(w,'net',k)
        color=teal if hi<0 else rust if lo>0 else grey
        if not stress:a.text(-.045,i,label,ha='right',va='center',transform=a.get_yaxis_transform(),fontsize=11.4)
        a.errorbar(m,i,xerr=np.array([[m-lo],[hi-m]]),fmt='o',color=color,ms=6,capsize=3.1,elinewidth=2,capthick=1.5)
        t=f'{m:+.1f}' if stress else f'{m:+.2f}'
        ha='right' if (stress and k in ('tan_match','matched')) or (not stress and k in ('unsigned','root_match','null')) else 'left'
        a.annotate(t,(lo if ha=='right' else hi,i),xytext=(-8 if ha=='right' else 8,0),textcoords='offset points',ha=ha,va='center',color=color,fontsize=10.3,weight='bold',bbox=dict(fc=light if i%2==0 else 'white',ec='none',pad=1.15))
fig.text(.032,.063,'Bars show nominal paired 95% intervals. Scales differ. Both classical controls shown here use the circuit’s exact pulse settings.',color=grey,fontsize=10.8)
fig.savefig('signed_interference.png',dpi=145)
