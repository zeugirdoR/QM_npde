from loop_summary import *
from loop_time import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
ink='#142f42';sub='#476174';red='#b54524';teal='#007467';blue='#325c97';gray='#687a88';grid='#d8e1e5'
w=rows();t=read('time')['rows']
assert len(w)==240 and len(t)==30
deep=read('deep')['rows']
for r,r2 in zip(w,deep,strict=True):
    assert r['seed']==r2['seed']
    r['res'].update(r2['res'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.5,6.8),facecolor='white')
def note(x,y,s,sz=10.5,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.034,.919,'Closing the loop preserves marginals but leaves an accuracy gap',19,ink,True)
note(.034,.858,'240 test datasets   /   4,096 density cells   /   65,536 output rows per fit   /   All measurement outcomes retained',11)
note(.034,.766,'A   Coherent minus tuned dephased error',13,ink,True)
note(.548,.766,'B   Hellinger distance and fit time',13,ink,True)
note(.034,.707,'←  Coherence helps',10,teal,True)
note(.487,.707,'Dephasing helps  →',10,red,True,ha='right')
ax=fig.add_axes([.14,.246,.345,.41])
tests=[('All datasets',w)]+[(f'n = {n:,}',[r for r in w if r['n']==n]) for n in ds.SIZES]+[(case.capitalize(),[r for r in w if r['case']==case]) for case in ('joint','bend','mixture','blocks','chain')]
ax.axvline(0,color=ink,lw=1)
for j,(lab,part) in enumerate(tests):
    y=len(tests)-1-j;v,x,z=1000*interval(part,'coh4','deph4')
    color=teal if z<0 else red if x>0 else ink
    ax.plot([x,z],[y,y],color=color,lw=2)
    ax.scatter(v,y,color=color,s=40 if j else 61,marker='o' if j else 'D',zorder=3,edgecolor='white',linewidth=.55)
for y in [4.5,7.5]:ax.axhline(y,color=grid,lw=.9)
ax.set_xlim(-8,8);ax.set_ylim(-.6,8.6)
ax.set_yticks(range(9),[lab for lab,part in tests][::-1]);ax.set_xticks(range(-8,9,4))
ax.grid(axis='x',color=grid,lw=.6);ax.set_axisbelow(True)
ax.spines['left'].set_visible(False);ax.tick_params(length=0,pad=7)
ax.set_xlabel('Difference in mean Hellinger distance  ×  1,000',labelpad=9)
info=[('coh4','Coherent loop',blue),('deph4','Full dephasing',gray),('cut4','Dephase between rounds',gray),('deep','One round per dimension',blue),('deph','Dephased, same depth',gray),('swap4','Classical swaps',gray),('balanced_pilot','Pilot, fixed marginals',teal),('balanced_spectral','Spectral, fixed marginals',teal),('spectral','Spectral, unrestricted',ink)]
for x,s0,h in [(.548,'Estimator','left'),(.847,'Mean H','right'),(.96,'CPU ms','right')]:note(x,.707,s0,10,sub,True,ha=h)
for i,(k,l,col) in enumerate(info):
    y=.623-i*.046
    note(.548,y,l,10.4,col,i in [0,6,8])
    note(.847,y,f'{avg(w,k):.6f}',10.4,col,False,ha='right')
    note(.96,y,f'{median(t,k):.2f}',10.4,col,False,ha='right')
for y in [.676,.511,.418,.188]:fig.add_artist(plt.Line2D([.548,.96],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.548,.143,'Lower values are better in both columns.',9.9)
note(.034,.080,'A   Four-row circuits. Lines show paired 95% intervals. Each family contributes 48 datasets and each sample size contributes 80.',9.75)
note(.034,.038,'B   Single-thread CPU medians on 30 datasets include fitting and 1,024 queries. Circuit times are ideal simulations. No quantum hardware was timed.',9.75)
fig.savefig('closed_loop.png',dpi=175)
