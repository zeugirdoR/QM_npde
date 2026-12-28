"""Regenerate the scientific figure from the paired numerical results."""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
from report import read,val
from scipy.stats import t
blue='#235A90';ink='#172E40';muted='#4A6171';teal='#047566';red='#B04629';line='#DAE2E7'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':line})
R=read();sens=json.loads(Path('sensitivity.json').read_text())
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.9))
fig.subplots_adjust(top=.735,bottom=.22,right=.967,left=.082,wspace=.3)
fig.text(.028,.919,'Dissipation stabilizes the estimate. The readout costs accuracy.',fontsize=19,weight='bold')
fig.text(.029,.855,'All shots retained  /  Classical input rows  /  Lower Hellinger distance is better',fontsize=11.5,color=muted)
a.set_title('Accuracy and CPU time across 256 fits',loc='left',fontsize=12,weight='bold',pad=14)
for k,name,color,offset in [('forest','Forest',muted,(8,-3)),('grid','Grid smoother',teal,(6,0)),('hist','Matched counts',teal,(-15,19)),('steady','Equilibrium formula',blue,(-28,-24)),('shots','4,096 shots¹',red,(-60,18))]:
    x=np.median(val(R,k,'ms'));y=val(R,k).mean()
    a.scatter([x],[y],color=color,s=70,zorder=4,edgecolor='white',lw=1)
    a.annotate(name,(x,y),xytext=offset,textcoords='offset points',va='center',color=color,fontsize=10,weight='bold')
a.set(xlabel='Median fit + 1,024 queries (ms)',ylabel='Mean Hellinger distance',xlim=(.2,2.55),ylim=(.146,.174))
a.set_yticks([.15,.155,.16,.165,.17])
a.set_xticks([.5,1.,1.5,2.,2.5])
b.set_title('Readout error across 64 paired fits',loc='left',fontsize=12,weight='bold',pad=14)
shots=[256,1024,4096,16384,65536,262144];ix=np.arange(len(shots))
def diff(k):
    vals=1.e3*np.array([s['results'][k]['H']-s['results']['hist']['H'] for s in sens]).reshape(8,8)
    z=vals.var(1,ddof=1)/8
    return vals.mean(),t.ppf(.975,z.sum()**2/(z@z/7))*np.sqrt(z.sum())/8
d,h=np.array([diff('s'+str(s)) for s in shots]).T
b.axhline(0,color=muted,lw=1)
b.plot(ix,d,color=red,lw=1.7)
b.errorbar(ix,d,yerr=h,color=red,fmt='o',capsize=4,ms=6)
b.set_yscale('symlog',linthresh=.05,linscale=.85)
b.axhline(diff('steady')[0],color=blue,lw=1.45,ls='--')
b.set_ylim(-.052,22)
b.set_yticks([-.025,0,.05,.2,1,5,15],['−0.025','0','0.05','0.2','1','5','15'])
b.set_xticks(ix,[f'{s:,}' for s in shots]);b.tick_params(axis='x',labelsize=9)
b.set(xlabel='Shots per occupied split',ylabel='1,000 × (H of circuit − H of counts)',xlim=(-.35,5.42))
b.text(.16,.013,'Counts',color=muted,fontsize=9,weight='bold');b.text(.16,-.043,'Equilibrium',color=blue,fontsize=9,weight='bold')
b.text(3.05,6.2,'Higher error\nthan counts',color=red,fontsize=9,weight='bold')
for ax in (a,b):
    ax.set_axisbelow(True);ax.grid(axis='y',color=line,lw=.7,zorder=0)
    ax.tick_params(length=0,pad=7);ax.xaxis.labelpad=9;ax.yaxis.labelpad=8
fig.text(.03,.071,'¹ CPU time uses the exact classical sampling law. Hardware execution and data transmission were not timed.',color=muted,fontsize=9.6)
fig.text(.03,.031,'Right panel shows paired 95% intervals. The vertical scale is linear near zero and logarithmic above 0.05.',color=muted,fontsize=9.6)
plt.savefig('comparison.png',dpi=160,facecolor='white')
