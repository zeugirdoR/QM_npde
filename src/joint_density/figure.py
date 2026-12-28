"""Create the summary figure from the response law and matched simulations."""
import numpy as np, json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from roots import Grid
import fast_ab
from pathlib import Path
ink='#123247';muted='#4f6676';green='#087661';blue='#2a6092';rust='#b54b2a';gold='#d78b35';gray='#788c98';grid='#dae4e8'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.8,'text.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':muted,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
f=plt.figure(figsize=(14,6.75))
t=f.text
t(.04,.905,'Every outcome contributes. The joint readout still amplifies weak patterns.',fontsize=17.7,weight='bold')
t(.04,.847,'Two interacting Droplet memories    /    Ideal circuits    /    Measured cell probabilities give the density',fontsize=11.5,color=muted)
t(.04,.739,'A    Response to a known pattern',fontsize=13.4,weight='bold')
t(.04,.683,'Output contrast on a 4 × 4 grid, with exact probabilities',color=muted)
t(.50,.739,'B    Estimation error on the same 72 datasets',fontsize=13.4,weight='bold')
t(.50,.683,'Mean Hellinger distance to the true density. Lower is better.',color=muted)
ax=f.add_axes([.086,.259,.337,.333])
ax.set_xlim(0,.405);ax.set_ylim(0,.55)
ax.set_xticks([0,.1,.2,.3,.4]);ax.set_yticks([0,.1,.2,.3,.4,.5])
ax.tick_params(pad=5);ax.grid(axis='both',color=grid)
ax.set_xlabel('True contrast',labelpad=8)
g=Grid(2,2);y=1.-2.*((np.arange(g.M)//g.B)&1)
x=np.linspace(0,.4,81)
for name,label,c in [('AB','Two pulses',rust),('weak','Weaker pulses',blue),('base','No scattering',green)]:
    v=[fast_ab.law(g,np.sqrt((1+a*y)/g.M),name)@y for a in x]
    ax.plot(x,v,lw=2.45,color=c,label=label,ls='--' if name=='base' else '-')
ax.text(.014,.493,'Two pulses',color=rust,weight='bold',fontsize=10.4)
ax.text(.014,.437,'Weaker pulses',color=blue,weight='bold',fontsize=10.4)
ax.text(.014,.381,'No scattering',color=green,weight='bold',fontsize=10.4)
ax.text(.224,.226,'Ideal response',fontsize=9.8,color=green,rotation=31,ha='left',va='top')
j=json.loads(Path('routed.json').read_text());u=json.loads(Path('compare.json').read_text())[0]
assert all(m['seed']==n['seed'] for m,n in zip(j,u))
v=[('Classical selection',j,'select',green,0),('Classical pilot',j,'pilot',blue,0),('Uncoupled circuit',j,'pilot',gray,1),('Two pulses',u,'root_AB',gold,1),('Multiscale',j,'root_routed',rust,1),('Original encoding¹',j,'old_routed','#963b2b',1)]
b=f.add_axes([.64,.245,.313,.369]);b.set_xlim(0,.581);b.set_ylim(-.62,len(v)-.38)
b.set_yticks(range(len(v)),[w[0] for w in v[::-1]]);b.tick_params(pad=6)
b.set_xticks([0,.1,.2,.3,.4,.5]);b.grid(axis='x',color=grid)
for i,(_,rows,tag,col,k) in enumerate(v[::-1]):
    n=np.mean([r['res'][tag][k] for r in rows])
    b.barh(i,n,height=.56,color=col)
    b.text(n+.011,i,f'{n:.3f}',weight='bold',va='center',fontsize=10.8,color=col)
t(.04,.102,'The two-pulse response has slope 1.396 at zero contrast.',color=muted,fontsize=10.6)
t(.04,.060,'Relabeling the residual outcomes cannot correct that slope.',color=muted,fontsize=10.6)
t(.50,.102,'Each circuit uses 16 shots per grid cell on average, across the full grid.',color=muted,fontsize=10.4)
t(.50,.060,'¹ Multiscale scattering with the earlier centered input and the new readout.',color=muted,fontsize=10.4)
plt.savefig('joint_density.png',dpi=156,facecolor='white')
