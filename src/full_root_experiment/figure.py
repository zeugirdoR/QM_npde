"""Scientific summary of the full-state study."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import report,truth,bench,tasks
from roots import Grid
z=report.read();r=z[0];g=Grid(r['d'],r['bits']);X=truth.data('curve',g,r['N'],r['seed'])
color=LinearSegmentedColormap.from_list('density',['#f2f3eb','#bcd9d4','#66b3b8','#276e91','#172f5b'])
ink='#172e43';blue='#225887';teal='#057664';orange='#ae4a26';muted='#495f70';light='#dbe4ea'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.edgecolor':light,'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
fig=plt.figure(figsize=(13.6,7.6))
fig.text(.036,.93,'Learning the joint square-root density',fontsize=21,weight='bold')
fig.text(.037,.879,'One sinusoidal ridge, 4,096 observations and a 16 × 16 grid. Each panel shows probability density on the same scale.',fontsize=11,color=muted)
for i,(key,title) in enumerate([('truth','Population'),('raw','Empirical state'),('direct','Smoothed root state'),('grid','Classical grid smoother')]):
    a=fig.add_axes([.04+.225*i,.512,.185,.285])
    u=(np.arange(256)+.5)/256
    pts=np.stack(np.meshgrid(u,u),-1).reshape(-1,2)
    if key=='truth':p=tasks.pdf('curve',pts)
    else:p=bench.fit(key,g,X,r['seed'])[0].pdf(pts)
    axim=a.imshow(p.reshape(256,256),vmin=0,vmax=2.5,cmap=color,origin='lower',interpolation='nearest',extent=(0,1,0,1))
    a.set_title(title,weight='bold',fontsize=11,pad=9)
    a.set_xticks([]);a.set_yticks([])
    if i:a.set_xlabel('H = %.4f'%r['stats'][key]['H'],fontsize=10.2)
c=fig.colorbar(axim,cax=fig.add_axes([.918,.512,.011,.285]),extend='max',ticks=[0,1,2,2.5])
c.ax.tick_params(length=0,pad=6)
a=fig.add_axes([.208,.105,.736,.215])
fig.text(.037,.398,'Mean Hellinger distance across 256 fits',weight='bold',fontsize=14)
fig.text(.037,.358,'Lower is better. The exact circuit and its classical formula yield the same density.',fontsize=10.5,color=muted)
extra=json.loads(Path('extra.json').read_text())
data=[('Classical grid smoother',report.val(z,'grid').mean(),teal),('Tuned root smoothing',report.val(z,'tuned').mean(),blue),('Exact smoothed root',report.val(z,'direct').mean(),blue),('65,536 output shots',report.val(z,'shots').mean(),orange),('Empirical state',report.val(z,'raw').mean(),muted),('4,096 output shots',np.mean([s['stats']['s4096'] for s in extra]),orange)]
for j,(name,x,col) in enumerate(data):
    a.hlines(5-j,.135,x,lw=2.5,color=col,alpha=.67)
    a.scatter([x],[5-j],s=54,color=col,zorder=4)
    a.text(x+.005,5-j,'%.4f'%x,va='center',color=col,weight='bold')
a.set_yticks(range(6),[v[0] for v in data][::-1]);a.set_ylim(-.6,5.6)
a.set_xticks([.15,.20,.25,.30,.35,.40]);a.tick_params(length=0,pad=6)
a.set_xlim(.135,.401);a.grid(axis='x',color=light);a.set_axisbelow(True)
for side in ['top','right','bottom','left']:a.spines[side].set_visible(False)
fig.text(.037,.03,'Shot estimates use the entire sampled histogram after two fixed-point levels. No shots were discarded. All circuit results are simulations.',fontsize=9.7,color=muted)
plt.savefig('comparison.png',dpi=125,facecolor='white')
