"""Replot differences and timings from the saved paired records."""
import numpy as np,json,sys
from pathlib import Path
import matplotlib.pyplot as plt
from experiment import interval
def read(k):return json.loads(Path(k+'.json').read_text())
rows=read('fresh')[:288];T=read('timing')
ink='#182F43';teal='#00766A';gray='#486071';amber='#B34A27';grid='#DCE4E9';blue='#3B6492'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11.6})
fig=plt.figure(figsize=(14.8,7.05))
fig.text(.04,.921,'Overlapping sectors improve the pilot, with no clear lead over a blend',size=19.2,weight='bold')
fig.text(.04,.863,'Both estimators use the same pilot and four estimates fitted to subsets of the observations. Pulse strength and blend weight are 0.25.',fontsize=11.9)
fig.text(.04,.767,'A    Change in Hellinger distance',fontsize=14,weight='bold')
fig.text(.578,.767,'B    Median time from observations to 1,024 queries',fontsize=13,weight='bold')
a=fig.add_axes([.219,.238,.305,.46]);b=fig.add_axes([.728,.238,.224,.46])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=8);ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.9)
a.axvline(0,c=ink,lw=1.6)
a.set(xlim=(-195,285),ylim=(-.6,4.65),xticks=[-150,-75,0,75,150,225],yticks=[4,3,2,1,0],yticklabels=['Against original pilot','Against prior circuit','Against classical blend','8,192 shots vs blend','32,768 shots vs blend'])
for y,(x,z) in zip([4,3,2,1,0],[('device','root'),('device','old'),('device','blend'),('shot8192','blend'),('shot32768','blend')]):
    v,l,r=1.e6*interval(rows,x,z);c=teal if r<0 else amber if l>0 else blue
    a.plot([l,r],[y,y],lw=3,c=c,solid_capstyle='round');a.scatter(v,y,s=68,color=c,zorder=3)
    a.text(l-8 if y==3 else r+9,y,f'{v:+.1f}',ha='right' if y==3 else 'left',va='center',fontsize=11.3,c=c,weight='bold')
a.set_xlim(-217,270)
a.text(-209,4.43,'Lower error',color=teal,fontsize=10.5)
a.text(9,4.43,'Higher error',color=amber,fontsize=10.5)
a.set_xlabel('Circuit minus comparator in millionths of H',labelpad=12,fontsize=11.3)
b.set(xscale='log',ylim=(-.6,4.65),xlim=(1,11500),yticks=[4,3,2,1,0],yticklabels=['Original pilot','Classical blend','Exact CPU simulation','Host, free compilation','Host, QASM generation'])
b.set_xticks([1,10,100,1000,10000],labels=['1','10','100','1,000','10,000']);b.minorticks_off()
for y,k,c in zip([4,3,2,1,0],['root','blend','simulation','free_compile','host'],[blue,teal,blue,amber,amber]):
    x=np.median([np.median(r['times'][k]) for r in T])
    b.plot([1,x],[y,y],c=c,lw=3,alpha=.8);b.scatter(x,y,c=c,s=68,zorder=3)
    b.text(x*1.43,y,f'{x:,.0f}' if x>1000 else f'{x:.2f}',ha='left',va='center',color=c,weight='bold',fontsize=11)
b.set_xlabel('Milliseconds   ·   Log scale',labelpad=12,fontsize=11.3)
fig.text(.04,.102,'A    Paired 95% intervals on 288 new datasets. The first three rows use exact probabilities. Shot counts are per cell.',fontsize=11.4,c=gray)
fig.text(.04,.056,'B    Twelve timing cases. The host receives all counts instantly. These times exclude physical quantum execution.',fontsize=11.4,c=gray)
fig.savefig('preview.png' if '--preview' in sys.argv else 'sector_results.png',dpi=87 if '--preview' in sys.argv else 180)
