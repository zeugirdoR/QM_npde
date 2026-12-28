"""Recreate the figure from the verified depth and trial outputs."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import study
navy='#103147';teal='#087e77';clay='#b14a23';slate='#526c81';grid='#dbe6ea'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.6,'text.color':navy,'axes.labelcolor':slate,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titlecolor':navy,'axes.titleweight':'bold','axes.titlesize':13.5,'xtick.color':slate,'ytick.color':slate})
fig=plt.figure(figsize=(13.7,9.25),facecolor='white')
fig.text(.057,.949,'Spectral rotations keep a measurable signal',fontsize=22.5,weight='bold')
fig.text(.057,.908,'In the density benchmark, a classical second-order approximation matches the walk to about one millionth in mean Hellinger distance.',fontsize=11.6,color=slate)
def axes(rect,title,subtitle,axis='y'):
    ax=fig.add_axes(rect);ax.set_title(title,pad=33,loc='left')
    ax.text(0,1.055,subtitle,transform=ax.transAxes,fontsize=10.25,color=slate)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis=axis,color=grid,lw=.82);ax.set_axisbelow(True)
    return ax
D=study.read('spin_depth.json');w=[r for r in study.read('spin_results.json') if not r['case'].startswith('sign')]
a=axes([.074,.593,.381,.2],'A    Phase recurrence','Total variation from the starting law on a four-variable example')
q=D['depth'];n=np.array([z['n'] for z in q])
a.plot(n,[z['phase_tv'] for z in q],color=teal,lw=2.5,label='Exact phase')
a.plot(n,[z['walk_tv'] for z in q],color=slate,lw=2.1,label='Two-copy walk')
a.set_xlim(0,256);a.set_ylim(0,1.08);a.set_yticks([0,.2,.4,.6,.8]);a.set_xticks([0,64,128,192,256]);a.set_xlabel('Repetitions at fixed angles',labelpad=7)
a.legend(loc='upper left',frameon=False,ncol=2,fontsize=10.3)
b=axes([.567,.593,.383,.2],'B    Spectral response with dimension','Total variation from the starting law, in thousandths')
ds=D['dims'];k=[z['d'] for z in ds]
for key,col,name in [('walk',slate,'Walk'),('strict',teal,'Exact phase')]:
    b.plot(k,[1000*z[key] for z in ds],color=col,marker='o',lw=2.5,label=name)
b.set_ylim(0,8.6);b.set_xlim(3,21);b.set_xticks(k);b.set_yticks([0,2,4,6,8]);b.set_xlabel('Variables in the sign family',labelpad=7)
b.text(15,2.32,'Exact phase',color=teal,weight='bold');b.text(11,5.7,'Walk',color=slate,weight='bold')
c=axes([.181,.178,.274,.237],'C    Hellinger differences','Walk minus comparator, in millionths of H','x')
ks=['mix','returned','phase','hybrid','small'];labels=['Randomized pulses','Return records','Exact phase','Phase + marginals','Second order']
c.axvline(0,color=navy,lw=1.1)
for i,key in enumerate(ks):
    v,l,h=study.interval(w,'walk',key)*1.e6
    col=teal if h<0 else clay if l>0 else slate
    c.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',ms=6,color=col,capsize=4,lw=2.2)
c.set_yticks(range(len(ks)),labels);c.set_ylim(4.6,-.6);c.set_xlim(-18,4);c.set_xticks([-16,-12,-8,-4,0,4])
c.set_xlabel('Negative favors the walk',labelpad=7)
r=axes([.595,.178,.355,.237],'D    Five-qubit interference test','Probability of equal bits among all measured addresses')
rows=study.read('spin_examples.json')['programs']
for sign,col,label,x in [('plus',teal,'+ phase',-.16),('minus',clay,'− phase',.16)]:
    vals=[rows['contrast_'+sign+'_'+key]['rate'] for key in ('none','return','mix')]
    r.bar(np.arange(3)+x,vals,width=.28,label=label,color=col)
    for i,v in enumerate(vals):r.text(i+x,v+.025,f'{v*100:.1f}%',ha='center',weight='bold',fontsize=9.6)
r.set_xticks(range(3),['Coherent','Return records','Randomized']);r.set_ylim(0,1.06);r.set_yticks([0,.25,.5,.75,1],labels=['0','25%','50%','75%','100%'])
r.legend(loc='upper right',frameon=False,ncol=2,fontsize=10.3)
r.set_xlabel('Readout protocol',labelpad=7)
fig.text(.057,.071,'A–B   Ideal predictions for known input states. The pulse settings in A are fixed, while B follows the fitted rule as dimension changes.',color=slate,fontsize=10.25)
fig.text(.057,.043,'C   Paired nominal 95% intervals on 576 fresh datasets.     D   Simulated at larger angles than the estimator. Recorded controls require extra qubits.',color=slate,fontsize=10.25)
fig.savefig('spectral_rotations.png',dpi=180)
