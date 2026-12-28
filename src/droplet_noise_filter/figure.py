"""Final, independent cohorts only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,study as sc
r=sc.read('final_test.json');weak=sc.read('weak_test.json')
ink='#152d46';grey='#465f74';teal='#007a6d';rust='#b65322';blue='#3d639f'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'font.size':11,'axes.labelcolor':grey,'xtick.color':grey,'ytick.color':ink})
f=plt.figure(figsize=(13.2,6.0),facecolor='white')
f.text(.037,.918,'What survived the noise filter?',fontsize=21,weight='bold')
f.text(.038,.855,'The ideal circuit slightly improved Hellinger error. Weak six-variable interactions were harder to protect.',fontsize=12,color=grey)
axes=[f.add_axes([.211,.27,.282,.40]),f.add_axes([.61,.27,.35,.40])]
f.text(.038,.753,'1    Accuracy gain over each comparator',size=13.5,weight='bold')
f.text(.564,.753,'2    How often the true signal was preserved',size=13.5,weight='bold')
a=axes[0]
a.set_xlim(-.8,17);a.set_ylim(-.63,4.65)
y=np.arange(5)[::-1];a.set_yticks(y,['Starting estimate','Fixed dephasing','Root projection','Retuned dephasing','Classical averaging'])
a.axvline(0,c='#90a6b0',lw=1.2)
a.set_xticks([0,4,8,12,16])
for i,k in enumerate(['gradient','dephased','root','coherent','coherent']):
    m,l,h=sc.interval(r,k,'coherent')*1.e6
    a.plot([l,h],[y[i]]*2,c=teal,lw=2.5,solid_capstyle='round')
    a.scatter([m],[y[i]],s=65,c=teal if i<3 else ink,marker='o' if i<3 else 'D',edgecolors='white',zorder=5)
    a.text(h+.42,y[i],('%.2f'%m if m else 'Exact tie'),va='center',fontsize=10.5,color=ink)
a.set_xlabel('Decrease in mean Hellinger distance  ×  10⁶',labelpad=9)
a=axes[1];amps=[.08,.2,.36,.6,.85];x=np.arange(len(amps));a.set_xticks(x,[str(v) for v in amps])
a.set_ylim(0,118);a.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
for j,(n,col) in enumerate([(4096,blue),(65536,teal)]):
    v=[sum(t['res']['population_H']<1.e-11 for t in weak if t['case']==str(amp) and t['n']==n) for amp in amps]
    b=a.bar(x+(j-.5)*.405,np.array(v)*100/32,.35,color=col,label=f'{n:,} observations')
    a.bar_label(b,labels=[str(k)+'/32' for k in v],padding=2.5,size=8,color=ink)
a.set_xlabel('Population amplitude before binning',labelpad=9)
a.legend(loc='lower center',bbox_to_anchor=(.49,.94),ncol=2,frameon=False,fontsize=10,handlelength=1.2)
for j,a in enumerate(axes):
    for spine in a.spines.values():spine.set_visible(False)
    a.set_axisbelow(True);a.grid(axis='y' if j else 'x',color='#dbe4e9',linewidth=.8)
    a.tick_params(length=0,pad=7)
f.text(.038,.097,'Left   576 new datasets, with paired 95% intervals. The filter changed 123 predictions. Classical averaging and retuned dephasing reproduce the circuit.',size=10.6,color=grey)
f.text(.038,.043,'Right   32 new datasets per condition. Each bar counts learned filters that would leave the true binned law unchanged.',size=10.6,color=grey)
plt.savefig('droplet_noise_results.png',dpi=180)
plt.savefig('preview.png',dpi=90)
