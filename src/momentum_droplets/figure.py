"""Plot directly from the saved paired runs."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np,json
from pathlib import Path
import report
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#162f45',
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':'#475e72',
                     'ytick.color':'#22384c','xtick.major.size':0,'ytick.major.size':0})
a=report.read();b=json.loads(Path('stress.json').read_text());e=json.loads(Path('confirm.json').read_text())
m=[r['metrics'] for r in b if r['law']=='joint']
ink='#162f45';teal='#08796b';red='#b2452b';blue='#2a5f94';light='#dce6ec'
fig=plt.figure(figsize=(13.6,6.3),facecolor='white')
ax=fig.add_axes([.075,.284,.338,.392])
bx=fig.add_axes([.634,.284,.321,.392])
fig.text(.036,.901,'Scattering recovered the six-way signal. The accuracy gain varied.',fontsize=19.2,weight='bold')
fig.text(.036,.829,'Ideal circuit simulation   /   Every outcome retained   /   H is the continuous Hellinger distance to the population',color='#405f70',fontsize=11.8)
fig.text(.036,.741,'A    Magnitude of the six-way correlation',fontsize=13,weight='bold')
fig.text(.494,.741,'B    Adaptive estimate minus classical grid, in H',fontsize=13,weight='bold')
ax.set_ylim(0,.276);ax.set_xlim(-.56,2.56);ax.set_yticks([0,.05,.1,.15,.20,.25])
ax.set_xticks(range(3),['Pairwise\ntraining','All orders\nof training','True binned\npopulation'])
ax.grid(axis='y',color=light,lw=.8);ax.tick_params(pad=7)
for i,(val,col) in enumerate([(np.mean([r['pair'] for r in m]),blue),(np.mean([r['learned'] for r in m]),teal),(.425*np.sinc(.25)**6,ink)]):
    ax.bar(i,val,width=.66,color=col)
    if i==0:ax.scatter(i,val,marker='_',s=100,color=blue)
    ax.text(i,val+.009,'< 0.000001' if i==0 else f'{val:.5f}',ha='center',va='bottom',weight='bold',color=col,fontsize=11)
ys=[('Main study, exact',a,'adaptive'),('4,194,304 shots',b,'S4194304'),('1,048,576 shots',b,'S1048576'),('Extra study, exact',e,'adaptive')]
bx.set_yticks([3,2,1,0],[r[0] for r in ys]);bx.set_ylim(-.62,3.69)
bx.set_xlim(-.00195,.00195);bx.set_xticks([-.0015,-.00075,0,.00075,.0015])
bx.xaxis.set_major_formatter(FuncFormatter(lambda x,k:('0' if abs(x)<1.e-12 else f'{1000*x:+.2f}')))
bx.tick_params(pad=7);bx.grid(axis='x',lw=.8,color=light);bx.axvline(0,color=ink,lw=1.2)
for y,(_,r,key) in enumerate(ys[::-1]):
    v,l,u=report.interval(r,key,'grid')
    color=teal if u<0 else (red if l>0 else blue)
    bx.errorbar(v,y,xerr=[[v-l],[u-v]],fmt='o',color=color,capsize=5,lw=2.3,markersize=7.5)
    bx.text(v,y+.245,f'{v*1000:+.3f}',color=color,ha='center',fontsize=10.5,weight='bold')
bx.set_xlabel('Mean difference in thousandths of H',labelpad=5)
fig.text(.036,.116,'The full-order fit detected the planted frequency in all 64 trials.',fontsize=10.9)
fig.text(.036,.075,'The pairwise model used the same circuit and fitting budget.',fontsize=10.9)
fig.text(.494,.116,'Negative values favor the adaptive fit. Bars show paired 95% intervals.',fontsize=10.9)
fig.text(.494,.075,'The extra study used two different populations and 128 new samples.',fontsize=10.9)
fig.savefig('comparison.png',dpi=132)
