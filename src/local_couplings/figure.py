"""Reproduce the two statistical comparisons from archived, paired records."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import numpy as np,json
from summarize import read,vec
from shot_curve import COUNTS
r=[x for x in read() if x['cohort']=='main']
tensor=[x for x in json.loads(Path('tensor.json').read_text()) if x['cohort']=='main']
for x,y in zip(r,tensor):assert x['seed']==y['seed'];x['scores']['tt']=y
tape=json.loads(Path('shot_curve.json').read_text())
ink='#172e46';muted='#476075';sea='#00786b';rust='#ac471e';blue='#315eae';grid='#d8e3eb'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted})
fig=plt.figure(figsize=(12.4,6.55),facecolor='white')
fig.text(.035,.92,'Local couplings regularize the fit, with a cost in training and readout',fontsize=16.9,weight='bold')
fig.text(.035,.856,'Mean Hellinger distance to the continuous density   /   Lower is better',fontsize=11.6,color=muted)
fig.text(.035,.772,'The full test across four density families',fontsize=12.9,weight='bold')
fig.text(.035,.721,'256 paired data sets   ·   Exact fitted probabilities',color=muted)
fig.text(.535,.772,'The strongest case for the local circuit',fontsize=12.9,weight='bold')
fig.text(.535,.721,'64 new 4D mixtures   ·   4,096 observations per fit',color=muted)
a=fig.add_axes([.096,.223,.356,.445]);b=fig.add_axes([.596,.223,.356,.445])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,lw=.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,i:'%.3f'%x))
a.set_xscale('log');a.set_xlim(.245,128);a.set_ylim(.137,.263)
a.set_xticks([.3,1,3,10,30,100],['0.3','1','3','10','30','100']);a.minorticks_off()
a.set_yticks([.15,.17,.19,.21,.23,.25])
for key,name,c,offset,ha in [('free','Unrestricted optimum',muted,(5,5),'left'),('joint','Local circuit',sea,(-4,10),'right'),('fast','Compact classical',blue,(-14,-18),'left'),('tt','Tensor estimator',rust,(6,7),'left')]:
    x=np.median(vec(r,key,'ms'));y=vec(r,key).mean()
    a.scatter(x,y,s=67,color=c,marker='D' if key=='joint' else 'o',zorder=5)
    if key=='joint':name+='\n%.1f ms'%x
    a.annotate(name,(x,y),xytext=offset,textcoords='offset points',ha=ha,color=c,weight='bold')
a.set_xlabel('Median CPU time per fit in milliseconds (log scale)',labelpad=12)
b.set_xlim(-.28,3.31);b.set_ylim(.209,.239)
b.set_xticks(range(4),['65,536','262,144','1,048,576','4,194,304'])
b.set_yticks([.210,.215,.220,.225,.230,.235])
b.set_xlabel('Shots per circuit (eight circuits per fit)',labelpad=12)
h=[np.mean([r['H'][str(S)] for r in tape]) for S in COUNTS]
b.plot(range(4),h,'D-',lw=2,color=sea,zorder=5,markersize=6.5)
for i,y in enumerate(h):
    b.annotate('%.4f'%y,(i,y),xytext=[(0,9),(10,0),(9,6),(2,9)][i],textcoords='offset points',
        color=sea,weight='bold',ha='left' if i in [1,2] else 'center')
for k,name,c,yoff in [('fast','Compact classical',blue,.0011),('tt','Tensor estimator',rust,-.00225)]:
    y=np.mean([r['refs'][k] for r in tape])
    b.axhline(y,ls='--',color=c,lw=1.35)
    b.text(1.05 if k=='fast' else -.15,y+yoff,name+'   %.4f'%y,color=c,weight='bold',fontsize=9.7)
fig.text(.035,.088,'The local circuit beat the compact baseline on the fresh mixtures with exact probabilities. Its mean distance was 0.21367.',color=ink,fontsize=10.25)
fig.text(.035,.043,'The tensor estimator averaged 0.21331. The right panel includes simulated sampling in both model selection and final readout.',color=muted,fontsize=10.25)
fig.savefig('local_comparison.png',dpi=145)
