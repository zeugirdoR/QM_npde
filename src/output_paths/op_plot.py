"""Readout coefficients and observed changes in Hellinger distance."""
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,PowerNorm
import study,dynamic as dy,op
navy='#172d44';teal='#007c70';orange='#b34d28';gray='#506479';light='#dfe7eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.labelcolor':gray,'axes.titlecolor':navy})
fig=plt.figure(figsize=(12.6,6.5),facecolor='white')
fig.text(.045,.918,'More paths reach each cell, with no clear accuracy gain',fontsize=19,weight='bold')
fig.text(.045,.858,'The fitted rotation leaves accuracy nearly unchanged. At stronger rotations, averaging opposite signs works better.',color=gray,fontsize=11)
fig.text(.045,.758,'Which details reach each output?',fontsize=13.8,weight='bold')
fig.text(.045,.71,'Absolute coefficients for 64 cells with a uniform pilot',color=gray)
F=dy.Frame(np.ones(64)/8).apply(np.eye(64))
cm=LinearSegmentedColormap.from_list('weight',['#f0f4f6','#c1ddea','#60a3b8','#146379','#132e45'])
for i,(angle,lab) in enumerate([(0,'Mixer off'),(.35,'Rotation of 0.35 rad')]):
    ax=fig.add_axes([.045+i*.225,.267,.207,.39])
    M=F@op.rotate(np.eye(64),angle).T
    ax.imshow(abs(M[:,1:]),cmap=cm,interpolation='nearest',norm=PowerNorm(.48,vmin=0,vmax=.71),aspect='auto')
    ax.set_xticks([]);ax.set_yticks([])
    ax.set_xlabel(lab,labelpad=9,fontsize=10.2,weight='bold',color=navy)
fig.text(.045,.145,'Each row is a cell and each column is a detail address.',color=gray,fontsize=9.6)
fig.text(.045,.109,'Darker marks indicate larger contributions in the readout basis.',color=gray,fontsize=9.6)
fig.text(.534,.758,'Does coherent mixing help?',fontsize=13.8,weight='bold')
fig.text(.534,.71,'Coherent minus sign-averaged Hellinger distance × 10⁶',color=gray)
mains=[study.read('op_main.json'),study.read('op_rep.json')]
for idx,stress in enumerate((False,True)):
    ax=fig.add_axes([.66,.434-idx*.284,.30,.190])
    ax.axvline(0,c=navy,lw=1.1)
    ax.set_axisbelow(True);ax.grid(axis='x',color=light,lw=.6)
    ax.set_xlim((-1.2,18.5) if not stress else (-16,240))
    ax.set_xticks([0,5,10,15] if not stress else [0,50,100,150,200])
    ax.set_yticks([2,1,0],['0.015 rad','0.35 rad','π/4 rad'])
    ax.set_ylim(-.5,2.5);ax.tick_params(length=0,pad=5,labelsize=9.5)
    ax.text(-.42,1.075,('Higher-order densities' if stress else 'Ordinary densities'),weight='bold',transform=ax.transAxes)
    for i,(a,b) in enumerate([('net','twirl'),('strong','strong_twirl'),('broad','broad_twirl')]):
        for j,rows in enumerate(mains):
            sub=[z for z in rows if z['case'].startswith('sign')==stress]
            mu,lo,hi=1.e6*study.interval(sub,a,b)
            ax.errorbar(mu,2-i+.135-.27*j,xerr=[[mu-lo],[hi-mu]],fmt=['o','s'][j],color=[teal,orange][j],ms=5,lw=1.65,capsize=2.7,label=['Main','Repeat'][j] if i==0 else None)
    if idx==0:ax.legend(loc='lower right',bbox_to_anchor=(1.04,.95),frameon=False,ncol=2,fontsize=9,handletextpad=.35,columnspacing=1.3)
fig.text(.534,.048,'Positive values favor sign averaging. Bars show paired 95% intervals.',color=gray,fontsize=9.5)
fig.savefig('output_paths.png',dpi=180)
