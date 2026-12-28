"""Middle-cut compression and matched Hellinger effects."""
from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import study
navy='#172c43';teal='#007c70';orange='#b64929';gray='#52677b';light='#dfe7eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.labelcolor':gray,'axes.titlecolor':navy})
fig=plt.figure(figsize=(12.6,5.35),facecolor='white')
fig.text(.05,.915,'Growing memory changes the state more than the estimate',fontsize=19,weight='bold')
fig.text(.05,.85,'The first panel measures one cut of the history. The second compares final predictions on fresh data.',color=gray,fontsize=11)
ax=fig.add_axes([.075,.195,.30,.495]);bx=fig.add_axes([.59,.195,.365,.495])
rank=[s.split() for s in Path('hm_rank.txt').read_text().splitlines() if 'on-input' in s]
x=np.array([4,8,12,16,20])
ax.set_title('History components',loc='left',fontsize=14,pad=25,weight='bold')
ax.text(0,1.055,'Count needed to retain 99.9% of the squared norm',transform=ax.transAxes,fontsize=9.4,color=gray)
ax.set_yscale('log',base=2);ax.set_ylim(1.3,1750);ax.set_xlim(3.5,21.2)
ax.set_yticks([2,8,32,128,512,1024],['2','8','32','128','512','1,024']);ax.set_xticks(x);ax.set_xlabel('History bits',labelpad=8)
ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.7)
for name,color,label,where in [('broad',orange,'Broad',1.1),('primary',teal,'Selected',1.00)]:
    y=[int(s[7]) for s in rank if s[1]==name]
    ax.plot(x,y,marker='o',lw=2.25,color=color,ms=6)
    ax.text(20.55,y[-1]*where,f'{label}\n{y[-1]:,}',color=color,va='center',weight='bold',fontsize=10)
bx.set_title('Does coherence lower Hellinger distance?',loc='left',fontsize=14,pad=25,weight='bold')
bx.text(0,1.055,'Coherent minus matched dephased, with paired 95% intervals',transform=bx.transAxes,fontsize=9.4,color=gray)
bx.axvline(0,lw=1.1,c=navy)
bx.set_xlim(-12,31);bx.set_ylim(-.65,4.55);bx.set_xticks([-10,0,10,20,30])
bx.set_xlabel('Difference in millionths of Hellinger distance',labelpad=8)
bx.set_axisbelow(True);bx.grid(axis='x',c=light,lw=.7)
rep=study.read('hm_rep.json');rows=[(study.read('hm_results.json'),''),(rep,'2'),(rep,'8'),(study.read('hm_eight.json'),'')]
bx.set_yticks([3.5,2.5,1.5,.5],['2 folds · main','2 folds · repeat','8 folds · repeat','8 folds · fresh'])
for ii,(data,suffix) in enumerate(rows):
    for stress,c,marker,label,offset in [(False,teal,'o','Ordinary',.134),(True,orange,'s','Higher-order',-.134)]:
        w=[r for r in data if r['case'].startswith('sign')==stress]
        mu,lo,hi=1e6*study.interval(w,'net'+suffix,'matched_deph'+suffix)
        bx.errorbar(mu,3.5-ii+offset,xerr=[[mu-lo],[hi-mu]],color=c,marker=marker,ms=6,lw=1.7,capsize=3,label=label if ii==0 else None)
bx.legend(loc='upper right',bbox_to_anchor=(1.025,1.028),frameon=False,ncol=2,fontsize=9,labelcolor=navy,handletextpad=.35,columnspacing=1.25)
for a in (ax,bx):a.tick_params(axis='both',length=0,pad=5)
fig.text(.05,.034,'Each dataset contributes one paired loss. Negative values favor coherence. Only the two repeat rows share observations.',color=gray,fontsize=9.3)
fig.savefig('growing_memory.png',dpi=185)
