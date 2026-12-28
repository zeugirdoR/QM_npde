"""Gate-level phase scan and population Hellinger comparisons."""
import json,numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pairchip,device,study
from roots import fwht
ink='#142f41';muted='#506575';blue='#275985';teal='#007969';gray='#8899a4';coral='#ab4632';line='#dce6eb'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.7,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':muted,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(13.5,6.5))
fig.text(.035,.905,'Pulse order matters. The classical density estimator still leads.',fontsize=18,weight='bold')
fig.text(.035,.842,'Two interacting Droplet memories    /    Ideal gate simulation    /    Every outcome retained',fontsize=11.5,color=muted)
fig.text(.035,.735,'A    Same mode strengths, different phases',weight='bold',fontsize=13.1)
fig.text(.035,.681,'Probability of reading address zero for the two pulse orders',color=muted)
fig.text(.499,.735,'B    General multivariate density estimation',weight='bold',fontsize=13.1)
fig.text(.499,.681,'Mean Hellinger distance on 240 fresh datasets. Lower is better.',color=muted)
ax=fig.add_axes([.080,.277,.345,.304]);ax.set_xlim(-.03,1.03);ax.set_ylim(.16,.84)
ax.grid(axis='y',color=line)
ax.set_xticks([0,.25,.5,.75,1],['0','π/4','π/2','3π/4','π']);ax.set_yticks([.25,.5,.75],['25%','50%','75%']);ax.tick_params(pad=6)
y=np.linspace(0,1,300);z=np.linspace(0,1,17)
for rev,c,name in [(False,teal,'Phase first'),(True,coral,'Transfer first')]:
    v=-.25;offset=0 if rev else np.pi/2
    ax.plot(y,.5+v*np.cos(2*np.pi*y+offset),label=name,color=c,lw=2.)
    pts=[]
    for p in z:
        A=fwht(np.array([1.,np.exp(1j*np.pi*p)]))
        a,_=device.simulate(pairchip.compile_pair(A,'turn_detune' if rev else 'detune_turn',1))
        pts.append(a[0])
    assert np.max(abs(np.array(pts)-(.5+v*np.cos(2*np.pi*z+offset))))<1.e-12
    ax.scatter(z,pts,edgecolor=c,facecolor='white',lw=1.4,s=24,zorder=4)
ax.legend(loc='lower center',bbox_to_anchor=(.50,1.01),frameon=False,ncol=2,fontsize=10.2)
ax.set_xlabel('Relative phase of the two input amplitudes',color=muted,labelpad=6)
g=json.loads(Path('confirm.json').read_text())
bars=[('No interaction',np.mean([r['base'][1] for r in g]),gray),('Transfer first',np.mean([r['turn_detune'][1] for r in g]),coral),('Phase first',np.mean([r['detune_turn'][1] for r in g]),teal),('Same rule, exact',np.mean([r['detune_turn'][0] for r in g]),muted),('Classical selection',np.mean([r['grid'] for r in g]),blue)]
b=fig.add_axes([.639,.277,.320,.348])
b.set_xticks([0,.1,.2,.3],['0','0.10','0.20','0.30']);b.set_xlim(0,.307);b.grid(axis='x',color=line)
b.set_yticks(np.arange(5),[l for l,_,_ in bars[::-1]]);b.tick_params(pad=6);b.set_ylim(-.57,4.60)
for j,(label,v,c) in enumerate(bars[::-1]):
    b.barh(j,v,color=c,height=.52)
    b.text(v+.004,j,f'{v:.5f}',va='center',weight='bold',fontsize=10.4)
fig.text(.035,.107,'Points show ideal gate simulations at 17 input phases.',fontsize=10.5)
fig.text(.035,.060,'The lines give the exact probabilities for each pulse order.',fontsize=10.5,color=muted)
fig.text(.499,.107,'Phase first improved mean H by 0.00040 over the uncoupled circuit.',fontsize=10.5)
fig.text(.499,.060,'At eight times the phase shots, the difference was inconclusive.',fontsize=10.5,color=muted)
fig.savefig('mixing_results.png',dpi=136)
