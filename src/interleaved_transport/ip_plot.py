"""Recreate the scientific figure from the per-dataset and Schmidt records."""
from ip_summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
ink='#112f41';muted='#486275';teal='#007a70';c='#bd4a21';blue='#35589a';light='#d5e0e5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light})
fig=plt.figure(figsize=(12.7,6.3),facecolor='white')
def note(x,y,s,size=10,color=muted,bold=False,**kw):
    fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',**kw)
note(.035,.92,'Entanglement grew with depth. Dephasing gave lower mean density error.',16.4,ink,True)
note(.035,.864,'A    Entanglement at strong coupling',11.2,ink,True)
note(.514,.864,'B    Density-estimation error on new observations',11.2,ink,True)
note(.035,.807,'20 qubits   /   Inputs 0 and 1,023   /   a = 0.8, φ = π',10)
note(.514,.807,'24 qubits   /   Two stages   /   240 datasets   /   65,536 pairs per fit',10)
a=fig.add_axes([.098,.25,.316,.483]);b=fig.add_axes([.604,.25,.362,.483])
r=[z for z in read('rank')['single'] if z['m']==10 and z['x']==0 and z['phi']==np.pi]
assert [v['K'] for v in r]==[1,2,10,20]
ranks=[v['rank999'] for v in r]
a.set_ylim(0,1024);a.set_yticks([0,256,512,768,1024]);a.set_xticks(range(4),['1','2','10','20'])
a.bar(range(4),ranks,.64,color=[blue,blue,c,c])
for i,v in enumerate(ranks):a.text(i,v+27,str(v),ha='center',fontsize=11,color=ink,weight='bold')
a.set_ylabel('Central Schmidt terms for 99.9% weight',labelpad=8);a.set_xlabel('Number of phase stages',labelpad=9)
a.set_axisbelow(True);a.grid(axis='y',color=light,lw=.6)
w=ordinary()
b.axvline(0,color=ink,lw=1.1)
labels=['Bent chain','Blocks','Periodic chain','Six-way joint','Mixture','Overall']
for i,tag in enumerate(['bend','blocks','chain','joint','mixture','total']):
    rows=[z for z in w if tag=='total' or z['case']==tag]
    for j,dy,col in [('deph',.125,blue),('cross',-.125,teal)]:
        v,l,h=1000*interval(rows,'multi',j);y=5-i+dy
        b.plot([0,v],[y,y],lw=1.6,color=col,alpha=.42)
        b.errorbar(v,y,xerr=[[v-l],[h-v]],fmt='o',color=col,lw=1.15,capsize=2.6,ms=6 if tag=='total' else 4.9)
b.axhline(.51,color=light,lw=.8)
b.set_xlim(-3.1,11.5);b.set_ylim(-.48,5.5);b.set_xticks([-2,0,2,4,6,8,10])
b.set_yticks(range(6),labels[::-1]);b.spines['left'].set_visible(False);b.get_yticklabels()[0].set_fontweight('bold')
b.set_axisbelow(True);b.grid(axis='x',c=light,lw=.6);b.set_xlabel('1,000 × (coherent H − comparator H)',labelpad=9)
for ax in (a,b):ax.tick_params(length=0,pad=7)
note(.52,.754,'●   Full dephasing',9.9,blue);note(.697,.754,'●   Random bit swaps',9.9,teal)
note(.037,.099,'A   Higher rank makes low-bond state approximation harder.',9.35)
note(.512,.099,'B   Positive values favor the comparator. Whiskers give paired 95% intervals.',9.35)
note(.037,.048,'These are separate tests. A measures entanglement in a chosen circuit state. B measures Hellinger distance to the generating densities.',9.6,ink)
fig.savefig('interleaved_transport.png',dpi=175)
