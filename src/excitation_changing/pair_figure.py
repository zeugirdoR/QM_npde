import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import study,numpy as np
ink='#152e40';dark='#36586b';teal='#007566';red='#ad4f19';gray='#648093'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':ink,'xtick.color':dark,'ytick.color':ink,'axes.labelcolor':dark,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False})
fig=plt.figure(figsize=(13.6,6.5),facecolor='white')
fig.text(.050,.917,'Does creating excitation pairs improve the density estimate?',fontsize=21,weight='bold')
fig.text(.051,.858,'Each point compares the coherent circuit to one alternative. Negative values favor the coherent circuit.',fontsize=12,color=dark)
for k,(xx,y0) in enumerate([(.227,.29),(.719,.29)]):
    lab='net' if k==0 else 'mps48'
    names=['Matched dephasing','Exchange only','Tuned dephasing','Product approximation','Quadratic filter'] if k==0 else ['Dephased control','Quadratic filter','Product approximation','Spectral shrinkage']
    keys=['matched','exchange','deph','prod','quad'] if k==0 else ['deph','quad','prod','dual']
    rows=[w for w in study.read('pair_results.json') if not w['case'].startswith('sign')] if k==0 else study.read('wide_check.json')
    s=1e6 if k==0 else 1e3
    ax=fig.add_axes([xx,y0,.247 if k==0 else .238,.389])
    ax.set_ylim(-.5,len(keys)-.5);ax.set_yticks(list(range(len(keys)))[::-1],names)
    ax.tick_params(axis='both',length=0,pad=8)
    ax.set_xlim(*([ -155,230] if k==0 else [-2.8,6.65]));ax.set_xticks([-100,0,100,200] if not k else [-2,0,2,4,6])
    ax.grid(axis='x',c='#e0e9ed',lw=.8)
    ax.axvline(0,color='#68808b',lw=1.4)
    for z,key in enumerate(keys):
        y=len(keys)-z-1
        a,l,h=study.interval(rows,lab,key)*s
        color=teal if h<0 else red if l>0 else gray
        ax.plot([l,h],[y,y],color=color,lw=2.4,solid_capstyle='round')
        ax.plot(a,y,'o',ms=9,c=color,mec='white',mew=1.15)
    ax.set_xlabel('Difference in H  '+('× 10⁶' if k==0 else '× 10³'),labelpad=10)
    ax.set_title('Ordinary density laws' if k==0 else 'Largest network',fontsize=15,weight='bold',pad=31)
    ax.text(.5,1.04,'576 fits  /  5–13 sites' if k==0 else '16 high-order fits  /  73 sites',ha='center',transform=ax.transAxes,fontsize=11,color=dark)
fig.text(.051,.116,'Points show mean Hellinger distance for the circuit minus the comparator. Lines show nominal paired 95% intervals.',fontsize=11,color=dark)
fig.text(.051,.065,'The axes use different scales. The mean simulation error bound at 73 sites is 0.000000127. Both panels exclude shot noise.',fontsize=10.7,color=dark)
fig.savefig('excitation_changing.png',dpi=175)
