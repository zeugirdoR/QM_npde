"""Regenerate the figure from paired observations, with no external plotting dependencies."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np,study as sc
pair=sc.read('pair.json');main=sc.read('results.json');finite=sc.read('finite.json')
times=[r for r in sc.read('timing.json') if 'paircompact' in r['times']]
ink='#172e42';muted='#486076';blue='#006d72';orange='#b44922';line='#dae3e9';navy='#2c547a'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':muted,'ytick.color':ink,'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titlesize':13,'axes.titleweight':'bold','font.size':10.5})
fig=plt.figure(figsize=(13.5,8.4),facecolor='white')
fig.text(.045,.948,'Growing the memory population did not give a joint advantage',fontsize=20,weight='bold')
fig.text(.045,.908,'Simulations on the same observations within each comparison. Lower Hellinger distance is better.',fontsize=12,color=muted)
def group(rect,title,desc):
    ax=fig.add_axes(rect);ax.set_title(title,loc='left',pad=27)
    ax.text(0,1.035,desc,color=muted,fontsize=9.8,transform=ax.transAxes)
    ax.tick_params(length=0,pad=6);ax.grid(axis='x',color=line,lw=.8);ax.set_axisbelow(True)
    return ax
def plotdiff(ax,x,labels,xlim,ticks):
    ax.axvline(0,color=muted,lw=1)
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.45,-.55);ax.set_xlim(xlim);ax.set_xticks(ticks)
    for i,(mu,lo,hi) in enumerate(x):
        co=blue if hi<0 else orange if lo>0 else muted
        if i==len(labels)-1:ax.axhspan(i-.43,i+.43,color='#eff3f5',zorder=-1)
        ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],color=co,lw=2,capsize=3,fmt='o',ms=7 if i==len(labels)-1 else 5.5)
    ax.set_xlabel('Coherent H − dephased H   (× 10⁻⁶)',labelpad=6)
ax=group([.135,.57,.335,.23],'A   Overlapping pair memories','384 fits per row, with separate tuning at each size')
ss=['2','3','4','5','6','grow']
plotdiff(ax,[1e6*sc.interval(pair,'coherent'+s,'dephased'+s) for s in ss],['2','3','4','5','6','2 → 6'],(-6.4,7.4),[-6,-3,0,3,6])
ax=group([.619,.57,.335,.23],'B   One memory per variable','576 fits, one common setting per method')
families=['curve','chain','mixture','joint','blocks','bend',None]
plotdiff(ax,[1e6*sc.interval([r for r in main if f is None or r['case']==f],'coherent','dephased') for f in families],['Curved ridge','Chain','Mixture','Six-way','Blocks','Bent chain','Mean'],(-145,66),[-120,-80,-40,0,40])
ax=group([.135,.155,.335,.23],'C   Cost of reading the density','Growing pairs, 4,096 output cells, six histograms per fit')
rates=[256,4096,16384,65536];L=np.array(rates)*4096/1e6
x=np.array([1e6*sc.interval(finite,'coherent'+str(r),'coherent') for r in rates])
ax.set_xscale('log');ax.set_yscale('log');ax.plot(L,x[:,0],'-o',lw=2.1,color=orange)
ax.set_xticks(L,['1.05','16.8','67.1','268']);ax.set_yticks([5,20,100,500,1500],['5','20','100','500','1,500']);ax.set_ylim(2.7,3100)
ax.set_xlim(.6,490);ax.minorticks_off();ax.set_xlabel('Millions of shots per fitted density');ax.set_ylabel('Added H   (× 10⁻⁶)')
for j,((v,lo,hi),h) in enumerate(zip(x,L)):
    ax.annotate(f'{v:,.1f}',(h,v),xytext=(5,6),textcoords='offset points',fontsize=9,color=orange)
ax=group([.619,.155,.335,.23],'D   Time to answer 1,024 queries','Growing pairs, median of eight workload medians')
names=['dual','paircompact','pairhost','pairdhost'];vs=[np.median([np.median(r['times'][k]) for r in times]) for k in names]
ax.barh(range(4),vs,color=[blue,navy,orange,'#b67d61'],height=.56)
ax.set_yticks(range(4),['Classical shrinkage','Exact classical law','Coherent host','Dephased host'])
ax.set_xticks([0,4,8,12,16]);ax.set_xlim(0,18.4);ax.invert_yaxis();ax.set_xlabel('CPU time (ms) • device execution excluded')
for i,v in enumerate(vs):ax.text(v+.23,i,f'{v:.2f}',va='center',fontsize=10)
fig.text(.045,.042,'Bars in A and B show nominal paired 95% intervals. Teal favors coherence, orange favors dephasing and gray spans zero.',fontsize=10.2,color=muted)
fig.savefig('population_results.png',dpi=165);fig.savefig('preview.png',dpi=85)
