"""Create the comparison from the paired records."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from study import interval
def read(n):return json.loads(Path(n+'.json').read_text())
a=read('ablate');b=read('budget')
assert [r['seed'] for r in a]==[r['seed'] for r in b]
for r,s in zip(a,b):s['res']['root']=r['res']['root_fft']
ink='#142C40';teal='#00766D';red='#BB4D28';blue='#3866A3';grid='#DCE4EA'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11.5})
fig=plt.figure(figsize=(13.6,6.3),facecolor='white')
fig.text(.048,.918,'Scale selection improves the Droplet estimate',weight='bold',fontsize=21)
fig.text(.048,.862,'Mean Hellinger distance on 288 paired datasets. Both methods start from the same classical estimate.',fontsize=12.5)
ax=fig.add_axes([.226,.23,.275,.505]);bx=fig.add_axes([.628,.23,.321,.505])
for x in [ax,bx]:
    for edge in x.spines:x.spines[edge].set_visible(False)
    x.tick_params(length=0,pad=7);x.set_axisbelow(True)
fig.text(.048,.775,'A    Exact output probabilities',fontsize=13.2,weight='bold')
fig.text(.574,.775,'B    Cost of measuring the circuit',fontsize=13.2,weight='bold')
names=['Classical pilot','Unscaled interaction','Phase only','Scaled interaction','Classical root filter']
keys=['selector','unscaled_AB','phase_only','scaled_AB','root_fft'];ys=np.arange(4,-1,-1)
ax.axvline(0,color=ink,lw=1.25);ax.grid(axis='x',color=grid,lw=.9)
for y,k,c in zip(ys,keys,[blue,blue,blue,red,teal]):
    m,l,h=1000*np.array(interval(a,k,'scaled_AB'))
    ax.plot([l,h],[y,y],lw=2.5,color=c,solid_capstyle='round');ax.plot([m],[y],marker='o',ms=8,c=c)
ax.set(xlim=(-.524,1.106),xticks=[-.4,0,.4,.8],ylim=(-.6,4.6),yticks=ys,yticklabels=names)
ax.set_xlabel('Difference from scaled interaction × 1,000',labelpad=11,fontsize=11)
ax.get_yticklabels()[-1].set_color(teal);ax.get_yticklabels()[-2].set_color(red)
xx=np.arange(5);ratios=['16','128','1024','8192']
vals=np.array([interval(b,'hybrid'+k,'root') for k in ratios]+[interval(b,'ideal','root')])*1000
bx.axhline(0,c=teal,lw=1.9);bx.grid(axis='y',color=grid,lw=.9)
bx.plot(xx[:4],vals[:4,0],c=red,lw=2);bx.plot(xx[3:],vals[3:,0],c=red,ls=':',lw=1.7)
bx.errorbar(xx,vals[:,0],yerr=[vals[:,0]-vals[:,1],vals[:,2]-vals[:,0]],c=red,fmt='o',capsize=4,ms=7,elinewidth=1.6)
bx.set(xlim=(-.32,4.32),ylim=(-.16,2.18),xticks=xx,xticklabels=['16','128','1,024','8,192','Exact'])
bx.set_ylabel('Gap to classical root filter × 1,000',fontsize=11,labelpad=6)
bx.set_xlabel('Shots per cell for each circuit',fontsize=11,labelpad=11)
bx.text(.16,.088,'Classical root filter',c=teal,fontsize=10.5,weight='bold')
fig.text(.048,.072,'Lower is better. Bars show paired 95% intervals across datasets. The hybrid retains the known pilot when it wins validation.',fontsize=11,color='#405B6F')
fig.savefig('scale_results.png',dpi=180)
for k,v in zip(ratios+['exact'],vals):print(k,'hybrid minus root, x 1000',v)
