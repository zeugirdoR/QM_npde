from hyper_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ink='#122e44';sub='#49637a';red='#ad4229';teal='#00736e';blue='#3158a2';gray='#607989';grid='#d7e1e7'
sweep=read('nettime')['sweep'];w=get()+get('repeat');tm=read('time')['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.3,6.45),facecolor='white')
def note(x,y,s,sz=10,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.037,.912,'Four-way interference survives locally and fades in a dense memory',18.1,ink,True)
note(.037,.848,'The first signal requires four inputs from separate folds and three interaction edges. A classical formula recovers it.',11)
note(.037,.763,'A   One connected memory',13,ink,True)
note(.538,.763,'B   Density estimates on 480 datasets',13,ink,True)
note(.037,.696,'●  Fixed coupling',10,red,True);note(.202,.696,'●  Weaker cross-links as memory grows',10,teal,True)
ax=fig.add_axes([.11,.228,.367,.411])
m=sorted(set(v['m'] for v in sweep))
for k,col in [('fixed',red),('scaled',teal)]:
    y=[np.median([v[k] for v in sweep if v['m']==j]) for j in m]
    ax.plot(m,np.log10(y),marker='o',markersize=6,linewidth=2.1,color=col,markeredgecolor='white',markeredgewidth=.6)
ax.set_xscale('log',base=2);ax.set_ylim(-36,.3)
ax.set_yticks([0,-5,-10,-15,-20,-25,-30,-35])
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:'$10^{'+str(round(x))+'}$'))
ax.set_xticks(m[::2],[f'{v:,}' for v in m[::2]])
ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax.set_ylabel('Typical size of the signed score',labelpad=8);ax.set_xlabel('Nonconstant modes in one memory',labelpad=9)
info=[('coh','Coherent memory',red),('random','Irregular phase signs',sub),('hub','Dephased hubs',sub),('deph','Fully dephased',sub),('ideal','Exact classical circuit means',blue),('quartic','Classical cross-mode product',ink),('pair','Classical pair agreement',ink),('self','Classical four-fold agreement',teal),('spectral','Spectral shrinkage',ink)]
for x,s0,h in [(.538,'Estimator','left'),(.849,'Mean H','right'),(.963,'CPU ms','right')]:note(x,.696,s0,10,sub,True,ha=h)
for i,(k,label,col) in enumerate(info):
    y=.616-i*.049
    note(.538,y,label,10.1,col,i in [0,4,7]);note(.849,y,f'{mean(w,k):.6f}',10.1,col,False,ha='right');note(.963,y,f'{median(tm,k):.2f}',10.1,col,False,ha='right')
for y in [.664,.445,.198]:fig.add_artist(plt.Line2D([.538,.963],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.037,.085,'A   Median root mean square of ideal scores on 30 datasets. Each mode uses four qubits. Both axes are logarithmic.',9.7)
note(.037,.04,'B   Lower is better for both Hellinger distance and time. The finite-shot tests used 12-qubit groups. All times are CPU measurements.',9.7)
fig.savefig('nonlocal_memory.png',dpi=175)
