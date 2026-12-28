"""Held-out inference and CPU timings, direct calibration on 4096 cells."""
from xc_tables import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
c='#b74422';blue='#355895';teal='#00776c';ink='#112e42';muted='#465f70';light='#d5dee4';gray='#617580'
w=read('xc_refit')['rows'];times=[r for r in read('xc_time')['rows'] if r['source']=='refit']
assert len(times)==30 and len(w)==240
def ms(k):return np.median([np.median(r['times'][k]['fresh']) for r in times])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light})
fig=plt.figure(figsize=(12.45,5.9),facecolor='white')
fig.text(.034,.916,'Random bit swaps beat coherent transport across all five families',fontsize=18.5,weight='bold')
fig.text(.034,.853,'240 fresh datasets   /   4,096 density cells   /   65,536 pairs per fit   /   Each estimator calibrated on separate development data',fontsize=10.8,color=muted)
fig.text(.034,.758,'A   Where does the coherent circuit help?',fontsize=12.3,weight='bold')
fig.text(.533,.758,'B   Time to fit and answer 1,024 queries',fontsize=12.3,weight='bold')
a=fig.add_axes([.138,.23,.333,.434]);b=fig.add_axes([.584,.23,.383,.434])
for x,l,col in [(.041,'Dephased',blue),(.188,'Random bit swaps',teal)]:
    fig.text(x,.692,'●  '+l,color=col,fontsize=10)
fig.text(.537,.692,'Single-thread CPU simulation   /   Lower left is better',fontsize=10,color=muted)
a.axvline(0,c=ink,lw=1.05)
labs=['Bent chain','Six-way joint','Mixture','Periodic chain','Blocks']
for i,k in enumerate(['bend','joint','mixture','chain','blocks']):
    group=[r for r in w if r['case']==k]
    for j,dy,col in [('deph',.107,blue),('cross',-.107,teal)]:
        v,l,h=1000*interval(group,'echo',j);y=4-i+dy
        a.plot([0,v],[y,y],lw=1.5,c=col,alpha=.42)
        a.errorbar(v,y,xerr=[[v-l],[h-v]],fmt='o',color=col,lw=1.1,capsize=2.3,ms=5)
a.set_xlim(-4,15.2);a.set_ylim(-.5,4.5);a.set_xticks([-3,0,3,6,9,12,15]);a.set_yticks(range(5),labs[::-1]);a.spines['left'].set_visible(False)
a.set_axisbelow(True);a.grid(axis='x',c=light,lw=.6);a.set_xlabel('1,000 × (coherent H − comparator H)',labelpad=8)
a.text(-.08,-.28,'← Coherent better',transform=a.transAxes,fontsize=9.3,color=muted)
a.text(1.,-.28,'Comparator better →',ha='right',transform=a.transAxes,fontsize=9.3,color=muted)
b.set_xscale('log');b.set_xlim(1.3,79);b.set_ylim(.226,.342);b.set_yticks([.24,.26,.28,.30,.32,.34])
b.set_xticks([2,5,10,20,50],['2','5','10','20','50']);b.xaxis.set_minor_locator(NullLocator())
b.set_xlabel('Median CPU milliseconds  ·  log scale',labelpad=8)
b.set_ylabel('Mean Hellinger distance',labelpad=5);b.grid(c=light,lw=.65);b.set_axisbelow(True)
for ax in [a,b]:ax.tick_params(length=0,pad=6)
for k,name,col,xoff,yoff,align in [('echo','Coherent',c,0,9,'center'),('cross','Random bit swaps',teal,0,10,'center'),('deph','Dephased',blue,-8,-15,'center'),('walk','Random transport',gray,0,9,'center'),('pilot','Classical pilot',gray,-4,9,'left'),('spectral','Spectral',gray,5,-15,'center')]:
    x,y=ms(k),avg(w,k);b.scatter(x,y,s=56,c=col,zorder=3,edgecolors='white')
    b.annotate(name,(x,y),xytext=(xoff,yoff),textcoords='offset points',fontsize=9.3,ha=align,color=col,weight='bold' if k in ('echo','cross') else 'normal')
fig.text(.034,.045,'A   Whiskers show paired 95% intervals for each family.       B   Medians use 30 datasets. The quantum circuit ran in an exact classical simulator.',fontsize=9.55,color=muted)
fig.savefig('cross_coordinate_transport.png',dpi=185)
