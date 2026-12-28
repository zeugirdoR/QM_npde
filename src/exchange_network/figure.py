import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import study,numpy as np
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':'#172e40','xtick.color':'#415664','ytick.color':'#172e40','axes.labelcolor':'#415664','axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(13.5,6.65),facecolor='white')
fig.text(.054,.918,'Does coherent exchange improve the density estimate?',fontsize=22,weight='bold')
fig.text(.055,.858,'Each point shows mean Hellinger distance for the coherent circuit minus its comparator.  Lower favors coherence.',fontsize=12.2,color='#415664')
names=['Matched dephasing','Tuned dephasing','Classical quadratic filter','Classical spectral shrinkage']
ca,cb='#187670','#905323'
for stress,x0 in ((False,.251),(True,.646)):
    ax=fig.add_axes([x0,.284,.322,.39])
    ax.set_ylim(-.55,3.55)
    ax.set_yticks([3,2,1,0],names if not stress else [])
    if stress:
        ax.set_xlim(-2.77,2.77)
        ax.set_xticks([-2,-1,0,1,2])
    else:
        ax.set_xlim(-110,200)
        ax.set_xticks([-100,-50,0,50,100,150,200])
    ax.tick_params(axis='both',length=0,pad=8)
    ax.grid(axis='x',c='#e4ebef',lw=.85,zorder=0)
    ax.axvline(0,color='#697d88',lw=1.35)
    for y in [.5,1.5,2.5]:ax.axhline(y,c='#eef2f4',lw=.8)
    for method,yoff,color,symbol in [('net',.14,ca,'o'),('c',-.14,cb,'s')]:
        rows=study.read('net_results.json') if method=='net' else study.read('tune_mesh.json')['rows']
        w=[r for r in rows if r['case'].startswith('sign')==stress]
        scale=1e3 if stress else 1e6
        bnd=scale*np.mean([r.get('bound',0.) for r in w])
        for idx,key in enumerate(['matched','deph','quad','dual']):
            m,l,h=study.interval(w,method,key)*scale;y=3-idx+yoff
            if bnd>0:ax.plot([l-bnd,h+bnd],[y,y],color=color,lw=7,alpha=.18,solid_capstyle='round')
            ax.plot([l,h],[y,y],color=color,lw=2,solid_capstyle='round')
            ax.plot([m],[y],symbol,ms=7.8,c=color,mec='white',mew=.8)
    ax.set_xlabel('Difference in H  '+('× 10³' if stress else '× 10⁶'),labelpad=10)
    ax.set_title('High-order sign laws' if stress else 'Ordinary multivariate laws',fontsize=14.8,pad=29,weight='bold')
    ax.text(.5,1.042,'192 star  /  96 complete' if stress else '576 star  /  288 complete',horizontalalignment='center',transform=ax.transAxes,fontsize=10,color='#577182')
fig.legend(handles=[Line2D([],[],marker='o',color=ca,label='Star',lw=2),Line2D([],[],marker='s',color=cb,label='Complete graph',lw=2)],loc='center left',bbox_to_anchor=(.046,.733),frameon=False,fontsize=11.5,handlelength=1.7,labelspacing=.55)
fig.text(.055,.113,'Thin lines show nominal paired 95% intervals. Pale extensions add the mean simulation error bound for the complete graph.',fontsize=10.5,color='#415664')
fig.text(.055,.065,'The two panels use different scales. Each graph has independent test data and its own calibration. Scores exclude shot noise.',fontsize=10.5,color='#415664')
fig.savefig('exchange_network.png',dpi=175)
