import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np,json
from pathlib import Path
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#162f45',
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':'#475e72',
                     'ytick.color':'#22384c','xtick.major.size':0,'ytick.major.size':0})
a=[r for r in json.loads(Path('prefix.json').read_text()) if r['law']=='chain']
s=[r for r in json.loads(Path('tensor.json').read_text()) if r['law']=='chain']
ink='#162f45';teal='#08796b';red='#b2452b';blue='#2a5f94';light='#dce6ec'
fig=plt.figure(figsize=(13,6.0),facecolor='white')
ax=fig.add_axes([.084,.275,.364,.421])
bx=fig.add_axes([.581,.275,.36,.421])
fig.text(.035,.90,'Classical simulation stayed accurate as the number of channels grew',fontsize=18,weight='bold')
fig.text(.035,.830,'Correlated chain   /   1,024 observations per dimension setting   /   Hellinger distance H, lower is better',color='#405f70',fontsize=12)
fig.text(.035,.749,'A    Estimation error against the true density',fontsize=12.6,weight='bold')
fig.text(.525,.749,'B    Simulation error against the circuit',fontsize=12.6,weight='bold')
ax.set_ylim(0,.565);ax.set_xlim(-.52,2.52);ax.set_yticks(np.arange(0,.501,.1))
ax.set_xticks(np.arange(3),['16 variables','32 variables','48 variables'])
ax.grid(axis='y',color=light,lw=.8);ax.tick_params(pad=7)
for i,r in enumerate(a):
    for shift,k,color,lab in [(-.185,'H_lower',red,'Droplet lower bound'),(.185,'forest_full',teal,'Classical forest')]:
        val=r[k];x=i+shift
        ax.bar(x,val,width=.32,color=color)
        ax.text(x,val+.013,('≥'+f'{np.floor(val*1000)/1000:.3f}' if shift<0 else f'{val:.3f}'),ha='center',va='bottom',weight='bold',color=color,fontsize=10.3)
ax.text(.022,.949,'Droplet lower bound',transform=ax.transAxes,color=red,weight='bold',fontsize=10.5)
ax.text(.595,.949,'Classical forest',transform=ax.transAxes,color=teal,weight='bold',fontsize=10.5)
bx.set_yscale('log');bx.set_ylim(1.e-9,1.5);bx.set_xlim(-.12,3.83)
bx.set_xticks(np.arange(4),['4','16','32','64'])
bx.set_yticks([1,1.e-2,1.e-4,1.e-6,1.e-8]);bx.minorticks_off()
bx.tick_params(pad=7);bx.grid(axis='y',lw=.85,color=light)
for d,color in [(48,red),(32,blue),(16,teal)]:
    vals=[r['H_bound'] for r in s if r['d']==d]
    bx.plot(range(4),vals,'o-',color=color,linewidth=2,markersize=6)
    bx.text(3.09,vals[-1]*({48:1.4,32:.63,16:1.15}[d]),f'{d} variables',color=color,fontsize=10,va='center',weight='bold')
bx.set_xlabel('Maximum tensor-network bond dimension',labelpad=6)
fig.text(.035,.12,'The first seven variables give a lower bound for the full',fontsize=10.9)
fig.text(.035,.078,'Droplet error. Forest values use the full joint distribution.',fontsize=10.9)
fig.text(.525,.12,'The 48-variable circuit used 1,120 channels. At bond 64,',fontsize=10.9)
fig.text(.525,.078,'the numerical upper bound on simulation error was 0.00081.',fontsize=10.9)
fig.savefig('comparison.png',dpi=145)
