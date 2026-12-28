"""Generate one vector scientific figure from the stored numerical trials."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FormatStrFormatter

data=json.loads(Path('trials.json').read_text())
shots=json.loads(Path('resolution_trials.json').read_text())
fresh=json.loads(Path('fresh.json').read_text())
ink='#17364a'; muted='#4b6575'; grid='#dfe8ea'; teal='#00776d'; rust='#bb5127'; blue='#365e9c'; plum='#7e527d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
    'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
    'axes.axisbelow':True,'pdf.fonttype':42})
fig=plt.figure(figsize=(11.7,8.35))
fig.text(.054,.946,'Square-root density learning with noncommuting rotations',weight='bold',size=19)
fig.text(.054,.902,'Identical classical input rows and a full grid of output probabilities. Smaller values are better on both axes.',size=11,color=muted)
fig.add_artist(Line2D([.054,.955],[.877,.877],lw=1,color=grid,transform=fig.transFigure))
fig.text(.054,.831,'A   Accuracy versus training and readout time',weight='bold',size=12.2)
fig.text(.054,.799,'Four-dimensional chain, 65,536 rows, 16 independent fits',size=9.7,color=muted)
fig.text(.545,.831,'B   Readout cost of a small accuracy lead',weight='bold',size=12.2)
fig.text(.545,.799,'Six-dimensional interaction, exact-amplitude training',size=9.7,color=muted)
ax=fig.add_axes([.111,.444,.365,.30])
ax.set_xscale('log');ax.set_xlim(.48,70);ax.set_ylim(.107,.306)
ax.set_xticks([.5,1,2,4,8,16,32,64],['0.5','1','2','4','8','16','32','64'])
ax.set_yticks([.12,.16,.2,.24,.28]); ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.set_xlabel('Median CPU time (ms, logarithmic scale)',labelpad=10)
ax.set_ylabel('Mean Hellinger distance',labelpad=7)
ax.grid(True,axis='both',color=grid,linewidth=.75)
sub=[r['scores'] for r in data if r['law']=='chain' and r['N']==65536]
for key,label,col,xy,ha in [('histogram','Histogram',muted,(5,7),'left'),('gaussian','Gaussian',teal,(-6,-4),'right'),('walsh','Walsh',teal,(4,-11),'left'),('exact','Exact fit',blue,(7,-5),'left'),('exact_readout','Exact fit + readout',blue,(-8,6),'right'),('feedback','Feedback + readout',rust,(-8,5),'right')]:
    h=np.array([x[key]['H'] for x in sub])
    x=np.median([x[key]['ms'] for x in sub])
    ax.errorbar(x,h.mean(),yerr=h.std(ddof=1)/4,fmt='o',ms=6.5,color=col,capsize=3,zorder=4)
    ax.annotate(label,(x,h.mean()),xytext=xy,textcoords='offset points',ha=ha,color=col,weight='bold',fontsize=9)
ax2=fig.add_axes([.60,.444,.347,.30])
ax2.set_xscale('log',base=2);ax2.set_xlim(.86,87);ax2.set_ylim(.20344,.20515)
ax2.set_xticks([1,2,4,8,16,32,64],[str(x) for x in [1,2,4,8,16,32,64]])
ax2.set_yticks([.2036,.2040,.2044,.2048]);ax2.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
ax2.set_xlabel('Final readout shots (millions, logarithmic scale)',labelpad=10)
ax2.grid(True,color=grid,lw=.75)
tab=np.array(shots['rows'])
for j,label,color,lat in [(0,'Original Walsh',teal,.204038),(1,'Finer Walsh',plum,.203657),(2,'Exact amplitudes',blue,.20386)]:
    ax2.axhline(tab[:,j].mean(),color=color,ls='--',lw=1.3)
    ax2.text(1.01,lat,label,color=color,weight='bold',fontsize=8.5,bbox=dict(facecolor='white',edgecolor='none',pad=.35))
x=np.array(shots['shot_sizes'][2:])/1e6
ax2.errorbar(x,tab[:,5:].mean(0),yerr=tab[:,5:].std(0,ddof=1)/4,color=rust,fmt='o-',lw=1.8,ms=5,capsize=3)
ax2.text(5,.20483,'Finite readout',weight='bold',fontsize=9.2,color=rust)
fig.text(.054,.328,'The processor model is simulated. CPU times include model selection. The exact fit already returns the full density.',size=9.8,color=muted)
fig.text(.054,.301,'Vertical bars show one standard error over training sets. Panel B averages 48 simulated readouts per fit and shot budget.',size=9.8,color=muted)
fig.add_artist(Line2D([.054,.955],[.274,.274],lw=1,color=grid,transform=fig.transFigure))
fig.text(.054,.227,'C   Fresh six-dimensional test after refining the classical comparison',weight='bold',size=12.2)
for i,(key,label,col) in enumerate([('fine','Finer Walsh',plum),('state','Exact fit',blue),('feedback','Feedback + readout',rust)]):
    h,ms=np.array([r[key] for r in fresh]).T
    x=.055+i*.306
    fig.text(x,.178,label,size=10,weight='bold',color=col)
    fig.text(x,.13,'H = %.5f    %.2f ms'%(h.mean(),np.median(ms)),size=13,weight='bold',color=ink)
fig.text(.054,.070,'32 fresh data sets, 65,536 rows each. H is ordinary Hellinger distance against the continuous law. All shots count.',size=9.7,color=muted)
fig.savefig('root_comparison.pdf',metadata={'Title':'Hellinger distance and runtime for noncommuting Droplet circuits'})
