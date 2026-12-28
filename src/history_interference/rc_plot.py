"""Plot unconditional interference witness and paired Hellinger differences."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import study
A=study.read('rc_results.json');B=study.read('rc_rep.json')
w=study.read('rc_fit.json')
u=[np.array(w[f'rc_fit_cancel_{j}.qasm']['probabilities']) for j in (0,1)]
c=u[0];d=np.mean(u,0)
fig=plt.figure(figsize=(11.6,5.4),dpi=175)
ink='#133144';muted='#465F71';teal='#007768';orange='#BE4D29';gray='#677E8E'
fig.text(.046,.904,'The histories interfere. Does the density improve?',fontsize=19.3,weight='bold',color=ink)
fig.text(.046,.833,'A large change in the small circuit can coexist with a tiny change in estimation error.',color=muted,fontsize=11.5)
ax=fig.add_axes([.066,.245,.29,.423]);ax2=fig.add_axes([.586,.245,.364,.423])
ax.set_title('One-bit cancellation test',loc='left',pad=16,color=ink,fontsize=12,weight='bold')
for i,(v,k,col) in enumerate([(c,'Coherent',teal),(d,'Dephased',gray)]):
    X=np.arange(2)+(i-.5)*.32
    ax.bar(X,v,color=col,width=.288,label=k)
    for x,p in zip(X,v):ax.text(x,p+.028,f'{p:.0%}',ha='center',color=ink,fontsize=10)
ax.set_ylim(0,1.02);ax.set_yticks([]);ax.set_xticks([0,1],['A reads 0','A reads 1'])
ax.axhline(0,c=ink,lw=.7)
ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.08),frameon=False,fontsize=9.6,handlelength=1.1,labelcolor=muted)
ax2.set_title('Coherent minus dephased Hellinger distance',loc='left',pad=16,color=ink,fontsize=11.6,weight='bold')
ax2.axvline(0,c=ink,lw=1.1,zorder=1)
for i,stress in enumerate([False,True]):
    for j,(src,suffix) in enumerate([(A,''),(B,'2')]):
        rows=[r for r in src if r['case'].startswith('sign')==stress]
        m,l,h=1.e6*study.interval(rows,'net'+suffix,'matched_deph'+suffix)
        y=i*2.55+j;col=orange if l>0 else teal if h<0 else gray
        ax2.plot([l,h],[y,y],color=col,lw=2.5,solid_capstyle='round')
        ax2.plot(m,y,'o',ms=8.3,mec='white',mew=1.,mfc=col)
ax2.set_yticks([0,1,2.55,3.55],['Ordinary · main','Ordinary · replication','Higher-order · main','Higher-order · replication'])
ax2.set_xlim(-9,30);ax2.set_ylim(4.05,-.55)
ax2.set_xticks([-5,0,5,10,15,20,25,30]);ax2.grid(axis='x',color='#D9E1E7',lw=.6,zorder=0);ax2.set_axisbelow(True)
ax2.set_xlabel('Difference in millionths of H',labelpad=8,color=muted,fontsize=10)
for panel in (ax,ax2):
    for side in panel.spines.values():side.set_visible(False)
    panel.tick_params(axis='both',labelcolor=muted,labelsize=9.6,length=0,pad=6)
fig.text(.046,.057,'Right panel uses two-fold fits and paired 95% intervals. Positive differences favor dephasing. Every measurement is retained.',fontsize=9.9,color=muted)
fig.savefig('history_interference.png',facecolor='white')
