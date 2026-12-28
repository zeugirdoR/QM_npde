"""Recreate a two-panel comparison from the exact amplitude laws and saved scores."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from roots import Grid
import protected as e
from response import modevector,phasetest
ink='#132f41';gray='#526679';line='#d7e1e5';teal='#027866';blue='#2a5e95';rust='#b3502c';gold='#ac7925';soft='#758fa6'
mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':10.5,'axes.labelcolor':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':gray,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
f=plt.figure(figsize=(14,6.7));t=f.text
t(.036,.912,'Coherent reversal restores the signal slope. Classical selection still leads.',fontsize=17.6,weight='bold')
t(.036,.85,'Two entangled Droplets   /   Ideal circuit simulation   /   All joint outcomes used',color=gray,fontsize=11.6)
t(.036,.746,'A    A weak pattern on a 4 × 4 grid',weight='bold',fontsize=13.2)
t(.036,.69,'Output contrast versus true contrast. Unit slope is the target.',color=gray)
t(.491,.746,'B    Density estimation on 72 matched datasets',weight='bold',fontsize=13.2)
t(.491,.69,'Mean Hellinger distance to the true density. Lower is better.',color=gray)
g=Grid(2,2);chi=modevector(g)
a=f.add_axes([.083,.26,.327,.338])
a.set_xlim(0,.4);a.set_ylim(-.054,.56);a.grid(axis='both',color=line)
a.set_xticks([0,.1,.2,.3,.4]);a.set_yticks([0,.1,.2,.3,.4,.5]);a.tick_params(pad=6)
a.set_xlabel('True contrast',labelpad=8)
X=np.linspace(0,.4,81);Y=[]
for x in X:
    s=np.sqrt((1+x*chi)/g.M)
    old=e.fold(g,e.pos(g,s,'AB',reflect=True,forward_only=True))@chi
    echo=e.fold(g,e.pos(g,s,'AB',reflect=True))@chi
    Y.append([old,echo])
Y=np.array(Y);assert max(abs(Y[:,1]-X))<1e-12
for k,c in [(0,rust),(1,teal)]:a.plot(X,Y[:,k],lw=2.7,color=c)
a.text(.012,.475,'Previous slope   1.396',color=rust,weight='bold')
a.text(.012,.414,'Restored slope  1.000',color=teal,weight='bold')
r=json.loads(Path('witness.json').read_text())[0]
a.scatter([.2/1.01],[r['contrast']],edgecolors=teal,linewidth=2,facecolor='white',zorder=5,s=55)
a.annotate('Gate simulation',xy=(.2/1.01,.2/1.01),xytext=(.222,.066),fontsize=10,ha='left',color=gray,arrowprops={'arrowstyle':'-','color':gray,'shrinkB':6})
w=json.loads(Path('wide_echo.json').read_text())
v=json.loads(Path('trials.json').read_text())[0];assert len(w)==len(v)==72 and all(i['seed']==j['seed'] for i,j in zip(w,v))
bars=[('Classical selection',v,'sel_base',0,teal),('Classical pilot',v,'root_base',0,blue),('Uncoupled circuit',v,'root_base',1,soft),('Two pulses with echo',v,'root_reflected',1,blue),('Two pulses before echo',v,'raw_AB',1,rust),('Multiscale with echo',w,'reflect',1,blue),('Multiscale before echo',w,'raw_wide',1,rust)]
b=f.add_axes([.647,.232,.321,.39]);b.set_xlim(0,.456);b.set_ylim(-.65,len(bars)-.35)
b.grid(axis='x',color=line);b.set_xticks([0,.1,.2,.3,.4]);b.set_yticks(range(len(bars)),[r[0] for r in bars[::-1]]);b.tick_params(pad=7)
for j,(_,rows,key,i,col) in enumerate(bars[::-1]):
    h=np.mean([r['res'][key][i] for r in rows])
    b.barh(j,h,color=col,height=.56)
    b.text(h+.007,j,f'{h:.3f}',weight='bold',va='center',color=col,fontsize=10.3)
t(.036,.103,'For this single feature the entire response is exact.',color=gray)
t(.036,.061,'For multiple features the first correction can be cubic.',color=gray)
t(.491,.103,'Circuit fits use 16 times the grid size in shots and six readout replicates.',color=gray)
t(.491,.061,'Both before-and-after comparisons keep the same terminal reflections.',color=gray)
plt.savefig('echo_results.png',dpi=145,facecolor='white')
