from tri_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142f46';sub='#486176';rust='#b34d27';teal='#00766c';blue='#3158ab';grid='#d6e1e8'
w=read('follow');v=get()+get('repeat')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.9,6.65),facecolor='white')
def note(x,y,s,sz=10,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.04,.908,'More entanglement did not improve the density estimate',19,ink,True)
note(.04,.845,'Follow-up on 240 fresh datasets   /   15 modes   /   3 butterfly sweeps   /   64 samples per fitted circuit',11.3)
note(.04,.747,'A    State complexity across one balanced cut',12.25,ink,True)
note(.551,.747,'B    Change in Hellinger distance',12.25,ink,True)
note(.04,.686,'■  Largest pilot coefficients',10,blue,True)
note(.256,.686,'■  Modes with room to change',10,rust,True)
note(.551,.686,'Modes with room to change, minus each comparator',10,sub)
ax=fig.add_axes([.087,.275,.36,.352])
sizes=[256,4096,65536,None]
for k,col,dx in [('original',blue,-.179),('move',rust,.179)]:
    vals=[np.median([r['diag'][k]['rank'] for r in w if not n or r['n']==n]) for n in sizes]
    bars=ax.bar(np.arange(4)+dx,vals,width=.322,color=col)
    ax.bar_label(bars,padding=3,size=9.3,color=col,weight='bold')
ax.set_xlim(-.56,3.56);ax.set_ylim(0,145);ax.set_yticks([0,32,64,96,128]);ax.set_xticks(range(4),['256','4,096','65,536','Pooled'])
ax.set_ylabel('Median terms for 99.9% of weight',labelpad=8);ax.set_xlabel('Observations per dataset',labelpad=8)
ax.grid(axis='y',color=grid,lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax=fig.add_axes([.695,.275,.262,.352])
pairs=[('original','Largest coefficients'),('one','One sweep'),('deph','Full dephasing'),('zero','Phase set to zero'),('product','Single-site model'),('local','Classical local score')]
ax.axvline(0,color=ink,lw=1.1)
for j,(key,name) in enumerate(pairs):
    m,l,h=interval(w,'move',key)*1.e4
    c=rust if l>0 else sub
    ax.plot([l,h],[j,j],color=c,lw=2.3);ax.scatter(m,j,s=52,c=c,zorder=3,edgecolor='white',linewidth=.75)
ax.set_ylim(len(pairs)-.5,-.5);ax.set_yticks(range(len(pairs)),[n for _,n in pairs]);ax.set_xlim(-1.28,4.1);ax.set_xticks([-1,0,1,2,3,4]);ax.grid(axis='x',color=grid,lw=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
ax.set_xlabel('Mean difference  (× 10⁻⁴)',labelpad=8)
note(.04,.104,'A    Smaller values indicate easier compression across this cut. The maximum is 128. A high value alone cannot establish sampling hardness.',9.7)
note(.04,.056,'B    Positive values favor the comparator. Lines show pointwise paired 95% intervals. The follow-up used the same preset circuit settings for both selection rules.',9.5)
fig.savefig('three_sample.png',dpi=165)
