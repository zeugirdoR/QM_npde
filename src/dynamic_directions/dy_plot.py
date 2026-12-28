"""Display the rank and the interference test using stored measurements."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path
import numpy as np
import study
from matplotlib.gridspec import GridSpec
data=Path('dy_rank.txt').read_text().split('Selected policy depth sweep')[-1]
rows=np.array([list(map(float,z.split())) for z in data.splitlines() if z.startswith('0.3500000')])
assert rows.shape==(13,10)
A=study.read('dy_results.json');B=study.read('dy_rep.json')
fig=plt.figure(figsize=(11.4,6.0),dpi=170)
ink='#172F42';muted='#496074';teal='#00796D';orange='#BC562F';gray='#637990'
fig.text(.045,.91,'New directions appear, but their interference adds little',fontsize=18,color=ink,weight='bold')
fig.text(.045,.846,'Depth increases the algebraic rank. Removing only the new interference leaves nearly the same Hellinger error.',color=muted,fontsize=10.8)
gs=GridSpec(2,2,figure=fig,left=.101,right=.946,bottom=.196,top=.681,width_ratios=[.86,1],hspace=1.03,wspace=.58)
ax=fig.add_subplot(gs[:,0])
ax.plot(rows[:,2],rows[:,3],color=teal,lw=2.4,marker='o',ms=5)
ax.set_yscale('log',base=2);ax.set_yticks([2,8,32,128,512,2048,4096],['2','8','32','128','512','2,048','4,096'])
ax.set_xticks(np.arange(0,13,2));ax.set_xlabel('Number of controlled rotations',color=muted,fontsize=10.2,labelpad=7)
ax.text(.01,.78,'At full depth, only 0.009%\nof total mass lies outside\nthe original span.',transform=ax.transAxes,color=ink,va='top',fontsize=10.4)
ax.set_title('Schmidt rank in a 4,096-cell example',loc='left',color=ink,fontsize=11.5,fontweight='bold',pad=14)
axs=[ax]
for idx,(key,title) in enumerate([('matched_deph','All reference interference removed'),('matched_residual','Only new-path interference removed')]):
    ax=fig.add_subplot(gs[idx,1]);axs.append(ax)
    ax.axvline(0,color=ink,lw=1)
    for i,(db,suffix) in enumerate([(A,''),(B,'2')]):
        sub=[r for r in db if not r['case'].startswith('sign')]
        m,l,h=study.interval(sub,'net'+suffix,key+suffix)*1e6
        clr=teal if h<0 else orange if l>0 else gray
        ax.plot([l,h],[i,i],lw=2.7,color=clr,solid_capstyle='round')
        ax.plot(m,i,'o',ms=8,mfc=clr,mec='white')
    ax.set_ylim(1.52,-.52)
    ax.set_yticks([0,1],['Main study','Replication'])
    ax.set_title(title,loc='left',color=ink,fontsize=11.5,fontweight='bold',pad=14)
    ax.set_xlim((-150,15) if idx==0 else (-1.15,1.15))
    ax.set_xticks([-150,-100,-50,0] if idx==0 else [-1,-.5,0,.5,1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('-','−')))
    if idx==1:ax.set_xlabel('Coherent minus control, in millionths of H',color=muted,fontsize=10.2,labelpad=7)
for i,ax in enumerate(axs):
    for side in ax.spines.values():side.set_visible(False)
    ax.tick_params(axis='both',length=0,pad=5,labelcolor=muted,labelsize=9.5)
    ax.set_axisbelow(True);ax.grid(axis='x' if i else 'y',color='#DDE6EB',lw=.7)
fig.text(.045,.048,'Right panels use different scales. Negative values favor coherence. Bars are paired 95% intervals on ordinary densities with two folds.',color=muted,fontsize=9.5)
fig.savefig('dynamic_directions.png',facecolor='white')
