"""Outcome plot. Pair estimates use the identical ordered rows within a dataset."""
from pair_tables import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
ink='#132f44';muted='#465f70';grid='#dae2e7';teal='#007368';orange='#b84221';blue='#36599b';grey='#536672'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':grid,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(12.8,5.85),facecolor='white')
fig.text(.038,.918,'Two observations interfere, yet classical pair sampling remains competitive',weight='bold',fontsize=17)
fig.text(.038,.853,'Density estimates on 4,096 cells   /   480 paired datasets from five multivariate families   /   Lower Hellinger distance is better',color=muted,fontsize=11)
fig.text(.038,.762,'A   The small-budget result depends on tuning',weight='bold',fontsize=12)
fig.text(.543,.762,'B   Accuracy and cost at 65,536 pairs',weight='bold',fontsize=12)
w=[r for r in read('pair_fine') if not r['case'].startswith('sign')]
a=fig.add_axes([.089,.226,.38,.45])
a.axhline(0,c=ink,lw=.9)
for k,col,label,xgap in [('deph',blue,'Fully dephased',-.035),('cross',teal,'Random bit swaps',.035)]:
    vs=np.array([interval(w,'echo_'+str(s),k+'_'+str(s)) for s in SIZES])*1e3
    gap=vs[:,0];a.errorbar(np.arange(4)+xgap,gap,yerr=[gap-vs[:,1],vs[:,2]-gap],fmt='o-',lw=1.9,capsize=2,markersize=5.5,c=col,label=label)
u=[r for r in read('pair_budget') if r['fine']]
h=interval(u,'budget_echo','budget_cross')*1e3
a.scatter([0],[h[0]],s=45,marker='D',color=orange,zorder=4)
a.annotate('After tuning for 1,024 pairs\nBoth gaps ≈ +0.34',xy=(0,h[0]),xytext=(.09,8),fontsize=9.3,color=orange,arrowprops=dict(arrowstyle='->',color=orange,lw=1.0))
a.set_xticks(range(4),['1,024','4,096','16,384','65,536']);a.set_ylim(-8.5,18.2);a.set_xlim(-.19,3.17);a.set_yticks([-5,0,5,10,15])
a.set_ylabel('1,000 × (coherent H − control H)',labelpad=5);a.set_xlabel('Sampled observation pairs',labelpad=8);a.grid(axis='y',c=grid,lw=.6);a.set_axisbelow(True)
a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.075,1.177),ncol=2,fontsize=9.6,handlelength=1.5)
a.tick_params(length=0,pad=6)
fig.text(.543,.702,'Single-thread CPU time, including input and 1,024 queries',fontsize=10,color=muted)
b=fig.add_axes([.555,.216,.409,.446]);b.set_axis_off();b.set_xlim(0,1);b.set_ylim(-.5,6.65)
t=[r for r in read('pair_time')['rows'] if r['fine']]
def millis(k):
    N='1024' if k in ('pilot','spectral') else '65536'
    return np.median([np.median(r['times'][N][k]['cold']) for r in t])
for x,s,h in [(0,'Estimator','left'),(.563,'Mean H','right'),(.98,'Time (ms)','right')]: b.text(x,6.04,s,color=muted,fontsize=9.5,ha=h,weight='bold')
for j,(k,l,c) in enumerate([('echo','Coherent CZ',orange),('cs','Coherent π/2',orange),('deph','Fully dephased',blue),('cross','Random bit swaps',teal),('pilot','Classical pilot',grey),('spectral','Spectral shrinkage',grey)]):
    y=5.2-j;tm=millis(k);scorekey=k if k in ['pilot','spectral'] else k+'_65536'
    b.plot([0,.985],[y+.53,y+.53],c=grid,lw=.7)
    b.text(0,y,l,va='center',color=c,fontsize=10.3,weight='bold' if k in ['echo','deph'] else 'normal')
    b.text(.563,y,f'{avg(w,scorekey):.5f}',ha='right',va='center',fontsize=10.4)
    b.barh([y],[.252*tm/45.],left=.604,height=.28,color=c,alpha=.84)
    b.text(.98,y,f'{tm:.2f}',ha='right',va='center',fontsize=10.3)
fig.text(.038,.093,'A   Positive values favor the control. Lines use settings fitted to ideal probabilities. Whiskers show pointwise paired 95% intervals.',fontsize=9.6,color=muted)
fig.text(.038,.04,'B   Timings are medians over 30 datasets, starting with empty circuit caches. Quantum circuits were simulated. No quantum hardware was timed.',fontsize=9.6,color=muted)
fig.savefig('observation_pairs.png',dpi=185)
