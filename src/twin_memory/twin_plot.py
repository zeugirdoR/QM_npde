from twin_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#142f42';sub='#496275';red='#ad4229';teal='#00736e';blue='#3158a2';gray='#657d8a';grid='#d7e1e7'
w=read('shots');t=read('time')['follow'];r=read('follow')['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.5,6.75),facecolor='white')
def note(x,y,s,sz=10.5,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.034,.918,'Most of the gain over dephasing came from finite readout',19.2,ink,True)
note(.034,.855,'Two independent halves of the data write to one memory. Every shot contributes to the final density estimate.',11)
note(.034,.766,'A   Original settings, more shots',13,ink,True)
note(.545,.766,'B   New data and broader calibration',13,ink,True)
note(.034,.699,'●  Coherent',10,teal,True);note(.166,.699,'●  Fully dephased',10,red,True)
ax=fig.add_axes([.097,.255,.371,.398])
for k,col in [('deph',red),('coh',teal)]:
    y=[avg(w,k+j) for j in ['8','32','128','512','_ideal']]
    ax.plot(range(5),y,marker='o',markersize=6,linewidth=2.15,color=col,markeredgecolor='white',markeredgewidth=.6)
ax.set_ylim(.250,.312);ax.set_xlim(-.26,4.29)
ax.set_yticks(np.arange(.25,.311,.01));ax.set_xticks(range(5),['8','32','128','512','Exact'])
ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax.set_ylabel('Mean Hellinger distance',labelpad=9);ax.set_xlabel('Shots per group of modes and sign',labelpad=10)
info=[('coh','Coherent memory',teal),('deph','Fully dephased',red),('analytic','Classical dephased means',ink),('local','Classical uncoupled formula',ink),('pilot','Initial density estimate',gray),('spectral','Spectral shrinkage',gray),('blend_coh','Coherent blend',teal),('blend_analytic','Classical dephased blend',ink)]
for x,s0,h in [(.545,'Estimator','left'),(.848,'Mean H','right'),(.962,'CPU ms','right')]:note(x,.699,s0,10,sub,True,ha=h)
for i,(k,label,col) in enumerate(info):
    y=.62-i*.051
    note(.545,y,label,10.35,col,i in [0,2,6,7])
    note(.848,y,f'{avg(r,k):.6f}',10.35,col,False,ha='right')
    note(.962,y,f'{median(t,k):.2f}',10.35,col,False,ha='right')
for y in [.669,.389,.233]:fig.add_artist(plt.Line2D([.545,.962],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.545,.17,'Lower values are better in both columns.',10)
note(.034,.084,'A   Five readout replicates per dataset, averaged across 240 datasets. Exact uses the terminal probabilities directly.',9.85)
note(.034,.039,'B   A separate 240 datasets, 32 shots per sign and group. Times cover fitting and 1,024 queries on 30 datasets. Circuit times are CPU simulations.',9.85)
fig.savefig('twin_memory.png',dpi=175)
