from flow_time import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#152d44';sub='#4c6377';rust='#b3482a';teal='#00736e';blue='#3256a4';gray='#5b7084';grid='#d6e1e8'
sweep=read('scan')['scans'];w=get()+get('repeat');tm=read('time')['rows']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13.6,6.4),facecolor='white')
def note(x,y,s,sz=10,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.036,.915,'Conserved evidence moves even when the density is uniform',18.9,ink,True)
note(.036,.849,'The first twelve exchange layers preserve the total charge. Their local response is smaller than the noise from 64 shots.',11.25)
note(.036,.757,'A    How much the individual modes change',12.8,ink,True)
note(.525,.757,'B    Density estimates on 480 held-out datasets',12.6,ink,True)
ax=fig.add_axes([.089,.258,.376,.386])
for k,label,col,m,xx in [('data','●  Structured data',rust,'o',.035),('uniform','■  Uniform data',teal,'s',.193)]:
    y=np.mean([r['paths'][k]['interference'] for r in sweep],axis=0)
    ax.plot(range(13),y,marker=m,ms=5.3,lw=2,color=col,markeredgecolor='white',markeredgewidth=.7,ls='--' if k=='uniform' else '-')
    note(xx,.692,label,10,col,True)
shot=np.mean([r['diag']['shot'] for r in sweep])
ax.axhline(shot,ls=':',color=blue,lw=1.7)
ax.text(.1,shot-.013,'64-shot noise   %.4f'%shot,color=blue,fontsize=10,weight='bold')
ax.text(6.08,.047,'Structured   .0327',weight='bold',size=9.7,color=rust)
ax.text(6.08,.014,'Uniform      .0309',weight='bold',size=9.7,color=teal)
ax.set_ylim(-.002,.132);ax.set_xlim(-.26,12.35);ax.set_yticks([0,.03,.06,.09,.12]);ax.set_xticks(range(0,13,2));ax.grid(axis='y',color=grid,lw=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
ax.set_ylabel('RMS difference in mode scores',labelpad=9);ax.set_xlabel('Exchange layers',labelpad=8)
info=[('coh','Coherent cascade, 64 shots',rust),('deph','Fully dephased cascade',sub),('gap','Dephased after layer one',sub),('tree','Coherent tree, 64 shots',ink),('bare','No interactions, 64 shots',ink),('ideal','Cascade, exact means',blue),('butterfly','Butterfly, exact means',blue),('butterfly_mix','Classical butterfly averaging',teal),('local','Classical local score',teal)]
for x,s0,h in [(.525,'Estimator','left'),(.853,'Mean H','right'),(.961,'CPU ms','right')]:note(x,.693,s0,10,sub,True,ha=h)
for i,(k,label,col) in enumerate(info):
    y=.613-i*.049
    note(.525,y,label,10.2,col,i in [0,7,8]);note(.853,y,f'{mean(w,k):.6f}',10.2,col,i in [0,7,8],ha='right');note(.961,y,f'{median(tm,k):.2f}',10.2,col,i in [0,7,8],ha='right')
for y in [.662,.392,.191]:fig.add_artist(plt.Line2D([.525,.961],[y,y],transform=fig.transFigure,color=grid,lw=1))
note(.036,.091,'A    Lines compare exact coherent and dephased scores at identical settings on 120 datasets and matched uniform draws. The dotted line shows final readout noise.',9.1)
note(.036,.045,'B    Lower is better in both columns. Times cover fitting and 1,024 queries. All circuits were simulated on a CPU. Exact means exclude shot noise.',9.35)
fig.savefig('flow_memory.png',dpi=170)
