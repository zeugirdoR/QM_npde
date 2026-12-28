"""Plot fresh support-size sensitivity and the full grid population comparison from raw records."""
from pathlib import Path
import json,numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
z=json.loads(Path('sensitivity.json').read_text());g=json.loads(Path('general.json').read_text())
ink='#18364b';soft='#4b6170';blue='#24598b';teal='#047568';orange='#b45531';grid='#dce5e9'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.8,'text.color':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.axisbelow':True,'xtick.color':soft,'ytick.color':ink,
    'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(13.5,6.3),facecolor='white')
fig.text(.036,.90,'One scan finds more signals. The classical transform still wins on accuracy.',fontsize=18,weight='bold')
fig.text(.036,.835,'Mean Hellinger distance to the true density   /   Lower is better   /   Ideal circuit simulations with all outcomes counted',color=soft,fontsize=11.2)
fig.text(.036,.73,'A    Eight weak interactions',fontsize=13.5,weight='bold')
fig.text(.036,.675,'32 fresh datasets with 16,384 observations each',color=soft)
fig.text(.524,.73,'B    General multivariate estimation',fontsize=13.5,weight='bold')
fig.text(.524,.675,'288 datasets across six continuous populations',color=soft)
ax=fig.add_axes([.079,.263,.364,.353])
a=[r for r in z if r['s']==8];c=np.array([r['base'][0] for r in a]).mean();f=np.array([r['alt'][0] for r in a]).mean();v=np.array([r['ret'] for r in a]).mean((0,1))
for j,(label,col,values) in enumerate([('Qubit circuit',teal,[v[0],v[4]]),('Classical Walsh',blue,[c,f])]):
    x=np.array([0,1])+(j-.5)*.34
    ax.bar(x,values,width=.305,label=label,color=col)
    for u,y in zip(x,values):ax.text(u,y+.0022,f'{y:.4f}',ha='center',fontsize=10.7,color=col,weight='bold')
ax.set_ylim(0,.077);ax.set_xlim(-.53,1.53)
ax.set_yticks([0,.02,.04,.06],['0','0.02','0.04','0.06']);ax.set_xticks([0,1],['Original threshold','Lower threshold'])
ax.tick_params(pad=6);ax.grid(axis='y',color=grid)
ax.legend(loc='upper right',bbox_to_anchor=(1.025,1.02),frameon=False,fontsize=10.2)
b=fig.add_axes([.685,.263,.256,.353]);b.grid(axis='x',color=grid);b.set_xlim(0,.30)
b.set_xticks([0,.1,.2,.3],['0','0.10','0.20','0.30']);b.set_yticks([2,1,0],['Qubit circuit','Same model, exact','Classical selection'])
b.set_ylim(-.57,2.52);b.tick_params(pad=7)
for j,(col,vv) in enumerate([(teal,np.mean([np.mean(r['raw'],0)[0] for r in g])),(soft,np.mean([r['matched'] for r in g])),(blue,np.mean([r['grid'] for r in g]))]):
    b.barh(2-j,vv,height=.52,color=col)
    b.text(vv+.006,2-j,f'{vv:.4f}',color=col,weight='bold',va='center',fontsize=10.8)
fig.text(.036,.118,'Lowering the threshold helped both estimators detect weak signals.',fontsize=10.5)
fig.text(.036,.074,'The small advantage at the original cutoff reversed.',fontsize=10.5,color=soft)
fig.text(.524,.118,'The exact version removes noise from estimating the coefficients.',fontsize=10.5)
fig.text(.524,.074,'The classical selector also chooses the form of smoothing.',fontsize=10.5,color=soft)
fig.savefig('adaptive_results.png',dpi=134)
