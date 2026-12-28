"""Make the comparison from the measured and audited records."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from pathlib import Path
import report
z=report.read();u=json.loads(Path('coverage.json').read_text())
a=[r for r in u if r['d']==10];navy='#122f43';soft='#4d6374';teal='#07796a';blue='#265a8f';gray='#8498a5';light='#dde6eb';orange='#ac4725'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,
                     'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.axisbelow':True,'xtick.color':soft,
                     'ytick.color':navy,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14.2,6.2),facecolor='white')
fig.text(.035,.903,'Coherent learning recovered joint signals. Classical estimators matched or beat it.',fontsize=18.1,weight='bold')
fig.text(.036,.841,'Mean Hellinger distance to the population    /    Lower is better    /    All circuit outcomes included    /    Ideal simulation',fontsize=11.5,color=soft)
fig.text(.036,.736,'A    General density estimation',fontsize=14,weight='bold')
fig.text(.036,.683,'384 datasets across six continuous populations',color=soft)
fig.text(.535,.736,'B    Four simultaneous 10-way correlations',fontsize=14,weight='bold')
fig.text(.535,.683,'32 datasets with 16,384 observations each',color=soft)
def panel(box,vals,xmax,marks):
    ax=fig.add_axes(box)
    ax.set_xlim(0,xmax);ax.set_xticks(marks,[f'{v:.2f}' if v else '0' for v in marks])
    ax.set_ylim(-.62,len(vals)-.4)
    ax.set_yticks(np.arange(len(vals)),[k[0] for k in vals[::-1]])
    ax.tick_params(pad=7)
    ax.grid(axis='x',color=light,lw=.85)
    for i,(label,v,col) in enumerate(vals[::-1]):
        ax.barh(i,v,height=.50,color=col)
        ax.text(v+.017*xmax,i,f'{v:.5f}',va='center',ha='left',fontsize=11,weight='bold',color=navy)
    return ax
p=[('Pairwise only','pairwise',gray),('All orders, ideal','coherent',teal),('65,536 draws','shots',orange),('Classical selection','grid',blue)]
panel([.151,.264,.334,.358],[(name,report.val(z,k).mean(),c) for name,k,c in p],.357,[0,.1,.2,.3])
panel([.666,.264,.284,.358],[('One search',np.mean([r['one'][0] for r in a]),gray),('Four stages',np.mean([r['four'][0] for r in a]),teal),('Classical Walsh',np.mean([r['four'][3] for r in a]),blue)],.139,[0,.04,.08,.12])
fig.text(.036,.118,'The ideal all-order law is exactly reproducible with three FFTs.',fontsize=11)
fig.text(.036,.071,'The finite readout uses the raw histogram of all draws.',fontsize=11,color=soft)
fig.text(.535,.118,'The four stages returned every marked direction 99.36% of the time.',fontsize=10.8)
fig.text(.535,.071,'The risk averages over all possible returned models, including misses.',fontsize=10.8,color=soft)
fig.savefig('coherent_results.png',dpi=142)
