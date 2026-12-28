from guard_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#152d44';sub='#4c6377';rust='#b3482a';teal='#00736e';blue='#3256a4';gray='#5b7084';grid='#d6e1e8'
sweep=read('shots');w=get()+get('repeat');net=read('retune')['rows'];tm=read('time')['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.6,6.4),facecolor='white')
def note(x,y,s,sz=10,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.036,.912,'The protected signal survives, but the interactions add little',18.8,ink,True)
note(.036,.846,'The same terminal measurement gives both a fixed agreement score and a changing quantum signal.',11.4)
note(.036,.761,'A   Signal strength across rounds',13,ink,True)
note(.521,.761,'B   Density estimation on 480 datasets',13,ink,True)
note(.036,.696,'●  Protected ZZ',10,teal,True);note(.18,.696,'●  Changing XX',10,rust,True);note(.325,.696,'●  Joint product',10,blue,True)
ax=fig.add_axes([.089,.235,.366,.41])
for i,col in [(0,teal),(1,rust),(2,blue)]:
    y=[np.mean([v['signals'][str(j)][i] for v in sweep]) for j in range(6)]
    ax.plot(range(6),y,marker='o',markersize=6.4,linewidth=2.25,color=col,markeredgecolor='white',markeredgewidth=.65)
ax.set_ylim(-.025,.825);ax.set_xticks(range(6));ax.set_yticks(np.arange(0,.81,.2));ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax.set_ylabel('Root mean square across modes',labelpad=9);ax.set_xlabel('Alternating rounds',labelpad=9)
info=[('net','One connected memory',rust),('net_deph','Dephased, same settings',sub),('fresh_deph','Dephased, separately tuned',sub),('net_ideal','Exact connected means',blue),('coh','Five-mode groups',ink),('gaps','Dephased between rounds',sub),('bare','Uncoupled, 64 shots',ink),('parity','Protected agreement alone',teal),('formula','Classical uncoupled formula',teal)]
for x,s0,h in [(.521,'Estimator','left'),(.848,'Mean H','right'),(.961,'CPU ms','right')]:note(x,.696,s0,10,sub,True,ha=h)
for i,(k,label,col) in enumerate(info):
    y=.618-i*.049
    note(.521,y,label,10.2,col,i in [0,3,8]);note(.848,y,f'{mean(net if k.startswith(("net","fresh")) else w,k):.6f}',10.2,col,False,ha='right');note(.961,y,f'{median(read("retune_time") if k=="fresh_deph" else tm,k):.2f}',10.2,col,False,ha='right')
for y in [.665,.446,.199]:fig.add_artist(plt.Line2D([.521,.961],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.036,.087,'A   Exact means on one 4,095-mode memory, averaged over 120 datasets. Signal strength alone does not measure accuracy.',9.8)
note(.036,.041,'B   Lower is better for both Hellinger distance and time. CPU times include fitting and 1,024 queries. All quantum circuits were simulated.',9.8)
fig.savefig('protected_memory.png',dpi=175)
