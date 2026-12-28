import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import study as sc, numpy as np
main=sc.read('results.json');extra={u['seed']:u for u in sc.read('cubic.json')}
for z in main:z['res']['cubic']=extra[z['seed']]['res']['cubic']
stress=sc.read('depth.json');tim=sc.read('timing.json');long=sc.read('fresh.json')
teal='#00716d';orange='#b64d25';ink='#172e43';steel='#496075';blue='#3c6494';lines='#d8e1e7'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':steel,'ytick.color':ink,'axes.labelcolor':steel,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titlesize':13,'axes.titleweight':'bold','font.size':10.5})
fig=plt.figure(figsize=(13.8,8.6),facecolor='white')
fig.text(.043,.945,'Repeated Droplet writes improve mean accuracy over dephasing',fontsize=19.5,weight='bold')
fig.text(.043,.9,'A third-order classical approximation comes close. More writes require smaller angles to avoid increasing error.',fontsize=12,color=steel)
def panel(rect,title,desc,grid):
    ax=fig.add_axes(rect);ax.set_title(title,loc='left',pad=29)
    ax.text(0,1.045,desc,color=steel,fontsize=10,transform=ax.transAxes)
    ax.tick_params(length=0,pad=6);ax.grid(axis=grid,color=lines,lw=.8);ax.set_axisbelow(True)
    return ax
ax=panel([.152,.571,.304,.226],'A    Accuracy across 576 fits','Coherent H minus the comparator, in millionths','x')
ax.axvline(0,color=steel,lw=1.)
methods=['matched','dephased','dual','independent','prior','cubic']
for i,k in enumerate(methods):
    v,lo,hi=1e6*sc.interval(main,'coherent',k)
    ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,lw=2,color=teal if hi<0 else steel,ms=6)
ax.set_yticks(range(6),['Matched dephasing','Retuned dephasing','Classical shrinkage','Uncoupled memories','Previous memory','Classical cubic'])
ax.set_xticks([-30,-20,-10,0,10]);ax.set_xlim(-34,13);ax.set_ylim(5.55,-.55);ax.set_xlabel('Lower favors coherence',labelpad=7)
ax=panel([.596,.571,.356,.226],'B    What happens at greater depth','192 three-variable fits, identical data at every depth','y')
N=[6,12,24,48,96];x=np.arange(len(N))
mean=lambda rows,key:np.mean([v['res'][key] for v in rows])
for key,label,c,marker in [('q','Angles / √laps',orange,'o'),('d','Dephased / √laps',blue,'s'),('action','Angles / laps',teal,'^')]:
    ax.plot(x,[mean(stress,key+str(k)) for k in N],color=c,marker=marker,label=label,lw=2,ms=5)
ax.set_xticks(x,list(map(str,N)));ax.set_xlabel('Number of writes',labelpad=7);ax.set_ylabel('Mean H');ax.set_ylim(.109,.167)
ax.legend(loc='upper left',frameon=False,fontsize=9.2)
ax=panel([.152,.166,.304,.225],'C    Readout erases the small gain','Coherent H minus classical cubic H, in millionths','y')
for i,k in enumerate(['4096','16384','65536','']):
    v,lo,hi=1e6*sc.interval(main,'coherent'+k,'cubic')
    ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',ms=7,color=orange if lo>0 else steel,capsize=5,lw=2)
    ax.text(i,v+18,f'{v:+.1f}',fontsize=10,ha='center',va='bottom',color=ink)
ax.set_xticks(range(4),['4,096','16,384','65,536','Exact']);ax.set_ylim(-22,306);ax.set_xlim(-.45,3.45)
ax.axhline(0,color=steel,lw=1);ax.set_xlabel('Shots per cell, pooled across 576 fits',labelpad=7)
ax=panel([.596,.166,.356,.225],'D    Time to return 1,024 density queries','Median CPU milliseconds across 12 workloads','x')
keys=['dual','bound','cubic','coherent','host','dhost']
vals=[np.median([np.median(r['times'][k]) for r in tim]) for k in keys]
ax.barh(range(6),vals,color=[teal,'#b7846f',teal,blue,orange,orange],height=.6)
ax.set_yticks(range(6),['Classical shrinkage','Cached circuit host','Classical cubic','Exact simulation','Coherent host','Dephased host'])
for i,v in enumerate(vals):ax.text(v+.3,i,f'{v:.2f}',va='center',fontsize=9.4)
ax.invert_yaxis();ax.set_xticks([0,5,10,15,20]);ax.set_xlim(0,24.5);ax.set_xlabel('Host timings exclude all quantum execution',labelpad=7)
fig.text(.042,.045,'Lower Hellinger distance is better. Error bars show nominal paired 95% intervals. All quantum outputs were simulated.',color=steel,fontsize=10.5)
fig.savefig('rewrite_results.png',dpi=165);fig.savefig('preview.png',dpi=84)
