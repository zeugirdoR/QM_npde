from weak_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#152d44';sub='#4c6377';rust='#b3482a';teal='#00736e';blue='#3256a4';gray='#5b7084';grid='#d6e1e8'
sweep=read('scan')['scans'];w=get()+get('repeat');tm=read('time')['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.6,6.4),facecolor='white')
def note(x,y,s,sz=10,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.036,.915,'The average charge shifts even on uniform data',20,ink,True)
note(.036,.849,'Two alternating layers on 4,095 modes. A direct classical agreement score gave the lowest mean Hellinger distance.',11.25)
note(.036,.757,'A    Change in mean charge',13,ink,True)
note(.521,.757,'B    Density estimates on 480 held-out datasets',12.7,ink,True)
ax=fig.add_axes([.092,.235,.365,.416])
for i,(k,name,col,marker,a,kind) in enumerate([('data','Structured',rust,'o',.036,'drift'),('uniform','Uniform',teal,'s',.148,'drift'),('zero','Zero angles',blue,'^',.242,'drift'),('data','Dephased',sub,'D',.356,'deph')]):
    x=[p['e'] for p in sweep[0]['curves'][k]]
    y=np.mean([[p[kind] for p in v['curves'][k]] for v in sweep],axis=0)
    ax.plot(x,y,marker=marker,markersize=5.8,linewidth=2,color=col,markeredgecolor='white',markeredgewidth=.65,ls='--' if i==1 else '-')
    note(a,.693,['●','■','▲','◆'][i]+' '+name,9.9,col,True)
ax.set_ylim(-.17,.009);ax.set_xlim(-.002,.082);ax.set_xticks(np.arange(0,.081,.02));ax.set_yticks(np.arange(-.16,.001,.04));ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax.set_ylabel('Final minus initial mean charge',labelpad=9);ax.set_xlabel('Pair creation angle  ε  (radians)',labelpad=9)
info=[('coh','Weak breaking, 64 shots',rust),('conserved','Exact conservation',ink),('deph','Dephased before both layers',sub),('gap','Dephased between layers',sub),('bare','No interactions, 64 shots',ink),('same_ideal','Exact coherent means',blue),('same_linear','First-order approximation',blue),('agreement','Direct classical agreement',teal),('pilot','Pilot alone',ink)]
for x,s0,h in [(.521,'Estimator','left'),(.848,'Mean H','right'),(.961,'CPU ms','right')]:note(x,.693,s0,10,sub,True,ha=h)
for i,(k,label,col) in enumerate(info):
    y=.613-i*.049
    note(.521,y,label,10.2,col,i in [0,7]);note(.848,y,f'{mean(w,k):.6f}',10.2,col,i in [0,7],ha='right');note(.961,y,f'{median(tm,k):.2f}',10.2,col,i in [0,7],ha='right')
for y in [.662,.392,.191]:fig.add_artist(plt.Line2D([.521,.961],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.036,.087,'A    Fixed settings on 120 structured datasets and matched uniform samples. Zero angles are a separate control. Dephasing uses structured data.',9.45)
note(.036,.041,'B    Lower is better in both columns. CPU times include fitting and 1,024 queries. All circuits were simulated. The two analytical rows use the coherent settings.',9.45)
fig.savefig('weak_memory.png',dpi=170)
