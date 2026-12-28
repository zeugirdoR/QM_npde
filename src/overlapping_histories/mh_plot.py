"""Build the two-panel figure from the paired scores and measured CPU snapshots."""
from mh_test import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullLocator
def read(name):return json.loads(Path(name+'.json').read_text())
data=[r for r in read('mh_fine') if r['d']*r['b']==12 and not r['case'].startswith('sign')]
times=[r for r in read('mh_fine_time')['rows'] if not r['case'].startswith('sign')]
assert len(data)==480 and len(times)==30
def speed(k):return np.median([np.median(r['ms'][k]) for r in times])
ink='#142d40';muted='#455e6d';gray='#d7e0e7';red='#bb4c2b';aqua='#00776e';blue='#3957a2'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.0,'text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':gray,'xtick.color':muted,'ytick.color':ink,'axes.spines.right':False,'axes.spines.top':False})
fig=plt.figure(figsize=(12.4,5.65),facecolor='white')
fig.text(.037,.926,'Interference helps against dephasing. Classical smoothing goes further.',fontsize=18,weight='bold')
fig.text(.037,.865,'Five multivariate families on 4,096 cells   /   480 paired datasets   /   4,096 or 65,536 observations per dataset',fontsize=11,color=muted)
ax=fig.add_axes([.14,.247,.325,.48]);bx=fig.add_axes([.576,.247,.395,.48])
fig.text(.037,.768,'A    How much does the echo help?',fontsize=12.5,weight='bold')
fig.text(.544,.768,'B    Time to fit and answer 1,024 queries',fontsize=12.5,weight='bold')
ax.axvline(0,color=ink,lw=1.1)
cats=['bend','mixture','chain','blocks','joint']; labs=['Bent chain','Mixture','Periodic chain','Blocks','Six-way joint']
for i,c in enumerate(cats):
    w=[r for r in data if r['case']==c]
    for v,delta,color,label in [('pop',.12,blue,'Fully dephased'),('local',-.12,aqua,'Local classical')]:
        x,l,r=1000*interval(w,'net',v)
        y=4-i+delta
        ax.plot([0,x],[y,y],lw=1.6,color=color,alpha=.48);ax.errorbar(x,y,xerr=[[x-l],[r-x]],color=color,fmt='o',markersize=5.5,lw=1.3,capsize=2,label=label if i==0 else None)
ax.set_yticks(range(5),labs[::-1]);ax.set_ylim(-.52,4.57);ax.set_xlim(-10.5,16.5);ax.set_xticks(range(-10,16,5))
ax.set_axisbelow(True);ax.grid(axis='x',c=gray,lw=.6);ax.set_xlabel('1,000 × (echo H − comparator H)',labelpad=7)
ax.tick_params(length=0,pad=6);ax.spines['left'].set_visible(False)
ax.text(.0,-.256,'← Echo better',transform=ax.transAxes,color=muted,fontsize=9.5);ax.text(1.,-.256,'Comparator better →',ha='right',transform=ax.transAxes,color=muted,fontsize=9.5)
for x,c,l in [(.047,blue,'Fully dephased'),(.213,aqua,'Local classical')]:
    fig.text(x,.716,'●  '+l,color=c,fontsize=10)
# Reserve room under the heading for the color key
ax.set_position([.14,.247,.325,.431])
bx.set_xscale('log');bx.set_xlim(.155,14.5);bx.set_ylim(.18,.351)
bx.set_xticks([.2,.5,1,2,5,10],['0.2','0.5','1','2','5','10']);bx.xaxis.set_minor_locator(NullLocator())
bx.set_yticks([.20,.23,.26,.29,.32,.35]);bx.set_xlabel('Median CPU time in milliseconds  ·  log scale',labelpad=7)
bx.set_ylabel('Mean Hellinger distance',labelpad=7)
bx.grid(c=gray,lw=.6);bx.set_axisbelow(True);bx.tick_params(length=0,pad=5)
for k,l,dx,dy,ha,c in [('off','Histogram',4,8,'left',muted),('pop','Fully dephased',9,6,'left',blue),('local','Local',12,-9,'left',aqua),('net','Coherent echo',8,-13,'left',red),('pinch','Midpoint dephased',1,12,'center',blue),('pilot','Classical pilot',-6,10,'center',aqua),('spectral','Spectral',5,10,'right',aqua)]:
    x,y=speed(k),avg(data,k);bx.scatter(x,y,s=55,edgecolor='white',linewidth=.8,color=c,zorder=3)
    bx.annotate(l,(x,y),xytext=(dx,dy),textcoords='offset points',fontsize=9.6,ha=ha,color=c,weight='bold' if k=='net' else 'normal')
fig.text(.037,.04,'A  •  Whiskers show pointwise 95% paired intervals.      B  •  Lower left is better. CPU timings use cached operators on 30 datasets. No QPU was timed.',fontsize=9.5,color=muted)
fig.savefig('overlapping_histories.png',dpi=190)
