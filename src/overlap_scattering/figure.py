"""Rebuild both panels from the verified tensor runs and the matching 72 datasets."""
from pathlib import Path
import json,re,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
ink='#102f41';muted='#476377';teal='#007665';navy='#2b5887';red='#b14a2c';rust='#c87339';line='#dbe4e8'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':muted,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
f=plt.figure(figsize=(14,6.7));txt=f.text
txt(.04,.907,'The matrix rank grows exponentially. The state still has a compact description.',weight='bold',fontsize=17.3)
txt(.04,.85,'Two registers of stored correlations   /   Overlapping scattering channels   /   All measurement outcomes retained',color=muted,fontsize=11.2)
txt(.04,.735,'A    Two ways to group the same bits',weight='bold',fontsize=13.3)
txt(.04,.68,'Rank across a cut, shown on a logarithmic scale',color=muted)
txt(.516,.735,'B    Density estimation on the same 72 datasets',weight='bold',fontsize=13.3)
txt(.516,.68,'Mean Hellinger distance to the true density. Lower is better.',color=muted)
a=f.add_axes([.088,.267,.342,.337])
rows=re.findall(r'm (\d+) rank max paired bond (\d+)',Path('paired.txt').read_text())
m,b=np.array(rows,int).T
assert np.all(b==3)
a.set_xlim(5,86);a.set_ylim(-3,84);a.set_yticks([0,20,40,60,80],['1',r'$2^{20}$',r'$2^{40}$',r'$2^{60}$',r'$2^{80}$'])
a.grid(axis='y',color=line);a.set_xticks(m);a.tick_params(pad=6)
a.plot(m,m-1,lw=2.5,color=red,marker='o',ms=6);a.plot(m,np.log2(b),lw=2.5,color=teal,marker='o',ms=6)
a.text(7,64,'Between registers',weight='bold',color=red,fontsize=10.8)
a.text(7,54,'Proved lower bound',color=muted,fontsize=10)
a.text(42,10,'Paired bits, maximum 3',color=teal,weight='bold',fontsize=10.5)
a.text(76,75,r'$2^{79}$',ha='right',color=red,fontsize=11)
a.set_xlabel('Address bits in each register',color=muted,labelpad=9)
W=json.loads(Path('wide.json').read_text());assert len(W)==72
bars=[('Classical selection','grid',teal,1),('Classical Fourier','base',navy,0),('Uncoupled circuit','base','#738ba1',1),('Two pulses','AB',rust,1),('Multiscale','wide',red,1),('Weaker multiscale','wide_weak','#893b29',1)]
ax=f.add_axes([.657,.245,.303,.369]);ax.set_xticks([0,.1,.2,.3,.4,.5]);ax.set_xlim(0,.605);ax.grid(axis='x',color=line)
ax.set_yticks(range(len(bars)),[r[0] for r in bars[::-1]]);ax.tick_params(pad=7);ax.set_ylim(-.62,len(bars)-.37)
for j,(_,k,c,i) in enumerate(bars[::-1]):
    x=np.mean([r[k] if k=='grid' else r['res'][k][i] for r in W])
    ax.barh(j,x,color=c,height=.58)
    ax.text(x+.012,j,f'{x:.3f}',va='center',weight='bold',color=c,fontsize=10.4)
txt(.04,.105,'The rank test uses a synthetic two-mode input. Each paired site',color=muted,fontsize=10.4)
txt(.04,.065,'holds the same bit position from both registers.',color=muted,fontsize=10.4)
txt(.516,.105,'Six multivariate families with 4,096 or 65,536 observations.',color=muted,fontsize=10.4)
txt(.516,.065,'Circuit results average six ideal finite-shot fits per dataset.',color=muted,fontsize=10.4)
plt.savefig('overlap_results.png',dpi=160,facecolor='white')
