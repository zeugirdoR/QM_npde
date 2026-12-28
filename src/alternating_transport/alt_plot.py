from alt_summary import *
from alt_time import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
ink='#152e40';sub='#4c6374';red='#af4325';teal='#007467';blue='#335897';gray='#667a8a';grid='#d8e1e5'
w=rows();t=read('time')['rows']
assert len(w)==240 and len(t)==30
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.4,6.7),facecolor='white')
def note(x,y,s,sz=10.5,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.035,.916,'Four-row circuits gain at small sample sizes',20,ink,True)
note(.035,.855,'Four observations per circuit   /   240 held-out datasets   /   4,096 density cells   /   65,536 measured rows per fit',11)
note(.035,.765,'A   Coherent minus tuned dephased error',13,ink,True)
note(.548,.765,'B   Accuracy and runtime',13,ink,True)
note(.035,.706,'←  Coherence helps',10,red,True)
note(.478,.706,'Dephasing helps  →',10,teal,True,ha='right')
ax=fig.add_axes([.14,.238,.34,.413])
tests=[('All datasets',w)]+[(f'n = {n:,}',[r for r in w if r['n']==n]) for n in ds.SIZES]+[(case.capitalize(),[r for r in w if r['case']==case]) for case in ('blocks','joint','chain','bend','mixture')]
ax.axvline(0,color=ink,lw=1)
for j,(lab,part) in enumerate(tests):
    y=len(tests)-1-j;v,x,z=1000*interval(part,'coh4','deph4')
    color=red if z<0 else teal if x>0 else ink
    ax.plot([x,z],[y,y],color=color,lw=2)
    ax.scatter(v,y,color=color,s=42 if j else 65,marker='o' if j else 'D',zorder=3,edgecolor='white',linewidth=.6)
for y in [4.5,7.5]:ax.axhline(y,color=grid,lw=.9)
ax.set_xlim(-2.85,2.85);ax.set_ylim(-.6,8.6)
ax.set_yticks(range(9),[lab for lab,part in tests][::-1]);ax.set_xticks(range(-2,3))
ax.grid(axis='x',color=grid,lw=.6);ax.set_axisbelow(True)
ax.spines['left'].set_visible(False);ax.tick_params(length=0,pad=7)
ax.set_xlabel('Difference in mean Hellinger distance  ×  1,000',labelpad=8)
info=[('coh4','Coherent exchange',red),('same_cut4','Dephase between links',blue),('deph4','Full dephasing',teal),('row4','Row exchanges only',gray),('same_none4','Remove nonlinear phases',gray),('pair','Random pair swaps',gray),('perm','Random group shuffle',gray),('pilot','Classical pilot',ink),('spectral','Spectral shrinkage',ink)]
for x,s0,h in [(.548,'Estimator','left'),(.846,'Mean H','right'),(.955,'CPU ms','right')]:note(x,.706,s0,10,sub,True,ha=h)
for i,(k,l,col) in enumerate(info):
    y=.622-i*.045
    note(.548,y,l,10.6,col,i in [0,2,7,8])
    note(.846,y,f'{avg(w,k):.6f}',10.4,col,False,ha='right')
    note(.955,y,f'{median(t,k):.2f}',10.4,col,False,ha='right')
for y in [.677,.585,.45,.36,.225]:
    if y==.585:continue
    if y!=.677:y-=.025
    fig.add_artist(plt.Line2D([.548,.955],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.548,.163,'Lower values are better in both columns.',10)
note(.035,.080,'A   Bars show pointwise 95% paired intervals. Each family contributes 48 datasets and each sample size contributes 80.',9.8)
note(.035,.038,'B   Median single-thread time for a fit and 1,024 queries on 30 datasets. Circuit times use an ideal CPU simulator. No quantum hardware was timed.',9.8)
fig.savefig('alt_four.png',dpi=165)
plt.close(fig)
from alt_replication import summary,load
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()):w=summary(load('replication'))
t=read('widetime')
fig=plt.figure(figsize=(13.4,6.7),facecolor='white')
note(.035,.916,'Eight rows beat full dephasing by a small margin',20,ink,True)
note(.035,.855,'The classical estimators achieved lower error and ran faster than the ideal circuit simulation.',12)
note(.035,.765,'A   Coherent minus tuned dephased error',13,ink,True)
note(.548,.765,'B   Accuracy and runtime',13,ink,True)
note(.035,.706,'●   Four rows',10.5,blue,True)
note(.19,.706,'◆   Eight rows',10.5,teal,True)
ax=fig.add_axes([.136,.25,.345,.395])
tests=[('All datasets',w)]+[(f'n = {n:,}',[r for r in w if r['n']==n]) for n in ds.SIZES]
ax.axvline(0,color=ink,lw=1)
for j,(_,part) in enumerate(tests):
    for g,dy,color,mk in [('4',.145,blue,'o'),('8',-.145,teal,'D')]:
        y=3-j+dy;v,x,z=1000*interval(part,'coh'+g,'deph'+g)
        ax.plot([x,z],[y,y],color=color,lw=2)
        ax.scatter(v,y,color=color,s=49,marker=mk,zorder=3,edgecolor='white',linewidth=.55)
for y in [.5,1.5,2.5]:ax.axhline(y,color=grid,lw=.8)
ax.set_xlim(-2.85,2.85);ax.set_ylim(-.5,3.5)
ax.set_yticks(range(4),[lab for lab,part in tests][::-1]);ax.set_xticks(range(-2,3))
ax.grid(axis='x',color=grid,lw=.6);ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.tick_params(length=0,pad=7)
ax.set_xlabel('Difference in mean Hellinger distance  ×  1,000',labelpad=9)
info=[('coh8','Coherent, eight rows',teal),('deph8','Fully dephased, eight rows',gray),('coh4','Coherent, four rows',blue),('pilot','Classical pilot',ink),('spectral','Spectral shrinkage',ink)]
for x,s0,h in [(.548,'Estimator','left'),(.837,'Mean H','right'),(.958,'CPU ms','right')]:note(x,.706,s0,10,sub,True,ha=h)
for i,(k,l,col) in enumerate(info):
    y=.602-i*.071
    note(.548,y,l,10.6,col,i in [0,3,4])
    note(.837,y,f'{avg(w,k):.6f}',10.4,col,False,ha='right')
    ms=median(t,'transfer8' if k=='coh8' else k)
    note(.958,y,f'{ms:,.2f}',10.4,col,False,ha='right')
for y in [.67,.428,.274]:fig.add_artist(plt.Line2D([.548,.958],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.548,.198,'Lower values are better in both columns.',10)
note(.035,.090,'A   Negative values favor coherence. Lines show paired 95% intervals across 240 test datasets, with 80 at each sample size.',9.9)
note(.035,.044,'B   Median single-thread CPU time on 15 datasets, including 1,024 queries. Each circuit fit used 65,536 measured rows. No hardware run.',9.9)
fig.savefig('alternating_transport.png',dpi=165)
