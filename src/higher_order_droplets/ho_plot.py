"""Pointwise uncertainty for the high-order contrast and the whole estimator."""
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import study
navy='#142f44';teal='#00786d';red='#b54b21';gray='#486579';line='#d9e4eb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'text.color':navy,'axes.labelcolor':gray,'axes.titlecolor':navy})
fig=plt.figure(figsize=(13.2,5.15),facecolor='white')
fig.text(.035,.903,'Three-way interference helps, but a cubic approximation helps more',fontsize=18,weight='bold')
fig.text(.035,.83,'Mean change in Hellinger distance with 95% paired intervals. Lower is better. Each comparison uses the same observations.',color=gray,fontsize=11)
spec=[(.185,'Against random signs','Change in millionths','contrast_neutral',1.e6,[-60,-40,-20,0],(-60,4),teal),
      (.465,'Against the cubic term','Change in millionths','contrast_hybrid',1.e6,[0,10,20,30],(-4,32),red),
      (.745,'Against no extra sweeps','Change in thousandths','off',1.e3,[0,2,4,6],(-.45,7.2),red)]
data=study.read('ho_main.json')+study.read('ho_repeat.json');res=study.read('ho_residual.json')
for r,s in zip(data,res):
    assert r['seed']==s['seed']
    r['res']['contrast_hybrid']=s['res']['contrast_hybrid']
for col,(x,title,sub,key,scale,ticks,limits,color) in enumerate(spec):
    ax=fig.add_axes([x,.275,.205,.368])
    ax.set_title(title,fontsize=12.3,weight='bold',loc='left',pad=26)
    ax.text(0,1.057,sub,transform=ax.transAxes,color=gray,fontsize=9.8)
    ax.set_xlim(limits);ax.set_xticks(ticks);ax.set_axisbelow(True)
    ax.axvline(0,c=navy,lw=1.1);ax.grid(axis='x',color=line,lw=.7)
    ax.set_ylim(-.6,3.6);ax.tick_params(axis='both',length=0,pad=6)
    ax.set_yticks([3,2,1,0],['Ordinary · main','Ordinary · repeat','Higher-order · main','Higher-order · repeat'] if not col else ['']*4)
    for i in range(4):
        w=[r for r in data if r['case'].startswith('sign')==bool(i//2) and r['part']==['main','repeat'][i%2]]
        avg,lo,hi=scale*study.interval(w,'contrast',key)
        ax.errorbar(avg,3-i,xerr=[[avg-lo],[hi-avg]],fmt=['o','s'][i%2],color=color,ms=6,lw=2,capsize=3.5)
        if col==2:ax.text(lo-.34,3-i,f'+{avg:.2f}',ha='right',va='center',fontsize=9.7,color=red)
fig.text(.035,.127,'The middle comparison keeps the full sign-averaged background and replaces only the interference term by its cubic expansion.',fontsize=10.4,color=gray)
fig.text(.035,.062,'The three sweeps use 0.18 radians and negative sign product. The final panel uses a scale 1,000 times larger.',fontsize=10.4,color=gray)
fig.savefig('higher_order_droplets.png',dpi=180)
