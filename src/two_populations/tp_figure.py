"""Plot paired differences from stored results. Does not run any estimator."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
import numpy as np
import study
A=study.read('tp_results.json')
B=study.read('tp_rep.json')
ink='#142E41';muted='#4A6271';win='#007C74';lose='#C44E30';gray='#697B88'
fig,axs=plt.subplots(2,2,figsize=(11.5,6.35),dpi=165)
fig.subplots_adjust(left=.232,right=.965,bottom=.164,top=.735,hspace=.62,wspace=.21)
fig.text(.033,.925,'When does the signed interaction help?',fontsize=21,weight='bold',color=ink)
fig.text(.034,.857,'Mean Hellinger difference × 1,000, with paired 95% intervals.  Values below zero favor the coherent circuit.',color=muted,fontsize=11.2)
fig.text(.033,.784,'Pilot share of sample',fontsize=10,weight='bold',color=muted)
for i,stress in enumerate((False,True)):
    label='High-order laws' if stress else 'Ordinary densities'
    for j in range(2):
        ax=axs[i,j]
        method=['matched','quad' if not stress else 'dual'][j]
        title=['Matched dephasing','Full-data classical correction' if not stress else 'Full-data spectral shrinkage'][j]
        ax.set_title(title,fontsize=11,loc='left',weight='bold',color=ink,pad=9)
        for y,(src,suff) in enumerate(((A,''),(B,'2'),(B,'8'))):
            rows=[r for r in src if r['case'].startswith('sign')==stress]
            key=method+(suff if not j else '')
            m,l,h=1000*study.interval(rows,'net'+suff,key)
            color=win if h<0 else lose if l>0 else gray
            ax.plot([l,h],[y,y],lw=2.3,c=color,solid_capstyle='round')
            ax.plot([m],[y],'o',color=color,mec='white',ms=8,mew=.9)
        if j==0:
            ax.set_yticks([0,1,2],['½    Main study','½    Replication','⅞    Replication'])
            ax.text(-.543,1.10,label,transform=ax.transAxes,color=ink,fontsize=11,fontweight='bold')
        else:ax.set_yticks([])
        ax.axvline(0,c=ink,lw=1.1,zorder=0)
        ax.set_ylim(2.5,-.5)
        ax.margins(x=.07)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.3g}'.replace('-','−') if abs(x)>1e-10 else '0'))
        ax.tick_params(axis='both',labelsize=10,labelcolor=muted,length=0,pad=6)
        ax.grid(axis='x',color='#DEE5E8',linewidth=.65,zorder=-2)
        ax.set_axisbelow(True)
        for side in ax.spines.values():side.set_visible(False)
fig.text(.034,.048,'Each panel uses its own scale.  The two replication rows use the same datasets.  Intervals are pointwise.',fontsize=10,color=muted)
fig.savefig('two_populations.png',facecolor='white')
