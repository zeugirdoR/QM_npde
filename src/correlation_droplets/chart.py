"""Plot paired H increments in a common unit. No benchmark runs needed."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,study as sc

rows=sc.read('interference.json')
names=['curve','chain','mixture','joint','blocks','bend',None]
labels=['Curved ridge  ·  2D','Chain  ·  4D','Beta mixture  ·  4D','Joint mode  ·  6D','Blocks  ·  3D','Bent chain  ·  4D','All six families']
ink='#152d45';muted='#486175';orange='#b44c20';teal='#00756b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':ink})
fig=plt.figure(figsize=(12.6,6.1),dpi=150,facecolor='white')
fig.text(.037,.927,'Where did the three-body circuit help?',size=21,weight='bold')
fig.text(.039,.866,'Each point is the change in mean Hellinger distance from using the coherent two-pass circuit.',size=12,color=muted)
for col,(base,title,bounds,ticks) in enumerate([('gradient','Against the classical gradient',(-325,840),[-200,0,200,400,600,800]),('dephased','Against the same circuit after dephasing',(-140,210),[-100,0,100,200])]):
    x0=[.201,.616][col];wid=[.37,.345][col]
    ax=fig.add_axes([x0,.235,wid,.485])
    y=np.array([6,5,4,3,2,1,-.25])
    ax.set_yticks(y,labels if not col else ['']*7)
    if not col:ax.get_yticklabels()[-1].set_weight('bold')
    ax.tick_params(axis='both',length=0,pad=8);ax.tick_params(axis='x',labelsize=10)
    ax.set_xlim(bounds);ax.set_xticks(ticks);ax.set_ylim(-.83,6.52)
    ax.axvspan(bounds[0],0,color='#eff8f5');ax.axvspan(0,bounds[1],color='#fdf5ef')
    for z in ticks:ax.axvline(z,color='#92a0a9' if z==0 else '#dde4e7',linewidth=1.1 if z==0 else .65)
    ax.axhline(.34,color='white',lw=4)
    for i,(a,name) in enumerate(zip(y,names)):
        group=[r for r in rows if name is None or r['case']==name]
        d,l,h=sc.interval(group,'reuse',base)*1.e6
        color=teal if d<0 else orange
        ax.plot([l,h],[a,a],lw=2.2 if i!=6 else 3.4,c=color,solid_capstyle='round')
        ax.plot(d,a,'o' if i!=6 else 'D',color=color,ms=6.7 if i!=6 else 7.8,mec='white',mew=1.05)
    for border in ax.spines.values():border.set_visible(False)
    fig.text(x0,.774,title,size=12.4,weight='bold')
    ax.set_xlabel('Change in H  ×  10⁶',labelpad=8)
fig.text(.038,.078,'Negative values favor the coherent circuit.',weight='bold',color=teal,size=10.8)
fig.text(.388,.078,'Positive values favor the comparison method.',weight='bold',color=orange,size=10.8)
fig.text(.038,.029,'Bars show paired 95% intervals. Each family has 96 fresh datasets. The panels use different scales. All circuits are simulated.',color=muted,size=10.2)
plt.savefig('correlation_results.png',dpi=170)
plt.savefig('preview.png',dpi=86)
