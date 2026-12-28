"""Rebuild the four-panel scientific figure from the saved experiments."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import study,costs
from matplotlib.ticker import FuncFormatter
navy='#132f45';teal='#007d78';orange='#b04e29';steel='#536d82';stripes='#dde6eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':navy,'axes.labelcolor':steel,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':navy,'ytick.color':steel,'xtick.color':steel,'axes.titlesize':13})
fig=plt.figure(figsize=(13.4,9.0),facecolor='white')
fig.text(.056,.949,'What changes when more Droplets interact?',fontsize=22,weight='bold')
fig.text(.056,.91,'Exact rank grows while the measured signal weakens. The same output remains accessible by classical matrix products.',fontsize=11.5,color=steel)
def axes(rect,title,subtitle,axis='y'):
    ax=fig.add_axes(rect)
    ax.set_title(title,pad=32,loc='left')
    ax.text(0,1.055,subtitle,transform=ax.transAxes,color=steel,fontsize=10.3)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True);ax.grid(axis=axis,color=stripes,lw=.9)
    return ax
y=study.read('cycle_examples.json')['rank'];x=[r['d'] for r in y]
a=axes([.071,.588,.379,.205],'A    Exact rank across the two blocks','Constructed binary density, equal singular values')
a.set_xticks(x);a.set_xlim(3,21);a.set_yscale('log',base=2)
a.plot(x,[r['rank'] for r in y],lw=2.7,color=teal,marker='o',ms=7)
a.set_yticks([2,4,8,16,32],labels=['2','4','8','16','32']);a.set_ylim(1.7,39)
a.set_xlabel('Number of variables',labelpad=7)
a.text(4.2,19,r'Rank $= 2^{d/4}$',color=teal,weight='bold',size=12)
b=axes([.572,.588,.376,.205],'B    Size of the interference term','Sum of absolute entries of the response before pulse weighting')
for name,col,label in [('local',steel,'Contrast decreases with cycle length'),('fixed',orange,'Fixed input contrast')]:
    b.plot(x,[r[name] for r in y],color=col,lw=2.5,marker='o',ms=6,label=label)
b.set_xticks(x);b.set_xlim(3,21);b.set_ylim(0,.207);b.set_yticks([0,.05,.10,.15,.20]);b.set_xlabel('Number of variables',labelpad=7)
b.text(10.8,.167,'Decreasing input contrast',color=steel,weight='bold',fontsize=10)
b.text(10.8,.019,'Fixed input contrast',color=orange,weight='bold',fontsize=10)
p=study.read('cycle_results.json');w=[z for z in p if not z['case'].startswith('sign')]
c=axes([.183,.171,.273,.244],'C    Paired loss differences','Coherent minus comparator, in millionths of H','x')
ks=['cubic','block','three','dephased','combined'];labels=['Classical cubic','Block dephasing','Three copies','Tuned dephasing','Classical hybrid']
c.axvline(0,color=navy,lw=1.2)
for i,k in enumerate(ks):
    v,l,h=study.interval(w,'coherent',k)*1e6
    col=teal if h<0 else orange if l>0 else steel
    c.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',ms=6,color=col,capsize=4,lw=2)
c.set_yticks(range(len(ks)),labels);c.set_ylim(4.6,-.6);c.set_xlim(-110,15);c.set_xticks([-100,-75,-50,-25,0])
c.set_xlabel('Negative favors coherence',labelpad=8)
time=costs.summary([z for z in study.read('cycle_costs.json')['rows'] if not z['case'].startswith('sign')])
r=axes([.66,.171,.289,.244],'D    End-to-end CPU time','Median milliseconds for fitting and 1,024 queries','x')
ks=['coherent','dephased','combined','cached','host'];labels=['Exact classical law','Dephased law','Classical hybrid','Cached host*','Build gates*']
for i,k in enumerate(ks):
    r.barh(i,time[k],height=.56,color=teal if i==0 else steel if i<3 else '#ca784d')
    r.text(time[k]+.21,i,'%.2f'%time[k],va='center',fontsize=10.3)
r.set_xlim(0,13.8);r.set_xticks([0,3,6,9,12]);r.set_yticks(range(len(ks)),labels);r.set_ylim(4.6,-.6)
r.set_xlabel('Milliseconds',labelpad=8)
fig.text(.056,.067,'C   576 datasets across six families. Bars show nominal paired 95% intervals. The separate high-order stress tests are in the report.',fontsize=10.3,color=steel)
fig.text(.056,.039,'D   *Host times include no device time, data transfer or hardware readout. The exact law runs entirely on a CPU.',fontsize=10.3,color=steel)
fig.savefig('many_body_results.png',dpi=180)
