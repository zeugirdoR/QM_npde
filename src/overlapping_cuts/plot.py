"""Regenerate the figure from saved numerical evidence."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,study
ink='#142e46';teal='#067870';rust='#bb522e';steel='#536c80';grid='#dce6ec'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.7,'text.color':ink,'axes.labelcolor':steel,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':ink,'ytick.color':steel,'xtick.color':steel,'axes.titlesize':13.4})
fig=plt.figure(figsize=(14,9.4),facecolor='white')
fig.text(.05,.95,'Overlapping cuts change the law, yet remain easy to simulate',fontsize=21.6,weight='bold')
fig.text(.05,.91,'The two-copy walk closes on four address vectors. A second-order classical estimator matches its mean Hellinger distance.',fontsize=11.8,color=steel)
def ax(rect,title,sub,axis='y'):
    a=fig.add_axes(rect);a.set_title(title,pad=32,loc='left')
    a.text(0,1.056,sub,transform=a.transAxes,fontsize=10.3,color=steel)
    a.tick_params(length=0,pad=6);a.set_axisbelow(True);a.grid(axis=axis,color=grid,lw=.85)
    return a
a=ax([.077,.592,.386,.201],'A    Three-qubit order test','Probability of the same event after reversing pulse order')
rows=study.read('examples.json')['programs']
for name,col,x,label in [('forward',teal,-.16,'Forward'),('reverse',rust,.16,'Reverse')]:
    p=rows['phase_'+name+'_ppp']['frequency']
    avg=np.mean([r['frequency'] for k,r in rows.items() if k.startswith('phase_'+name)])
    vv=[p,avg]
    a.bar(np.arange(2)+x,vv,width=.28,color=col,label=label)
    for i,v in enumerate(vv):a.text(i+x,v+.027,'%.2f%%'%(v*100),ha='center',weight='bold',size=10)
a.set_xlim(-.55,1.55);a.set_ylim(0,.91);a.set_xticks([0,1],['Coherent','Randomized signs']);a.set_yticks([0,.2,.4,.6,.8],['0','20%','40%','60%','80%']);a.legend(frameon=False,ncol=2,loc='upper right',fontsize=10.1)
b=ax([.568,.592,.382,.201],'B    Classical simulation time','Median milliseconds at 512 cells, excluding the initial fit')
z=[s for s in study.read('scaling.json')['repeated'] if s['bits']==9];x=np.arange(3)
for j,key,label,col in [(0,'dense_ms','Full two-copy state',steel),(1,'compressed_ms','Four vectors',teal)]:
    b.plot(x,[r[key] for r in z],color=col,marker='o',lw=2.4,ms=6,label=label)
b.set_xticks(x,[str(r['rounds']) for r in z]);b.set_yscale('log');b.set_yticks([.1,1,10,100],['0.1','1','10','100']);b.set_ylim(.09,160);b.set_xlim(-.05,2.3)
for r,key,col in [(z[-1],'dense_ms',steel),(z[-1],'compressed_ms',teal)]:b.text(2.07,r[key],f'{r[key]:.2f}',va='center',color=col,weight='bold')
b.set_xlabel('Passes over the three cuts',labelpad=8);b.legend(loc='upper left',frameon=False,fontsize=9.7,ncol=2)
w=[r for r in study.read('results.json') if not r['case'].startswith('sign')]
a=ax([.18,.185,.282,.226],'C    Paired loss differences','Walk minus comparator, in millionths of H','x')
keys=['onewalk','mix','returned','small','phase_noise']
labels=['Single-cut walk','Random pulses','Return records','Classical expansion','Random phases']
a.axvline(0,c=ink,lw=1.2)
for i,key in enumerate(keys):
    v,l,h=study.interval(w,'walk',key)*1.e6
    col=teal if h<0 else rust if l>0 else steel
    a.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',ms=6,color=col,capsize=4,lw=2)
a.set_yticks(range(len(keys)),labels);a.set_ylim(4.55,-.6);a.set_xlim(-46,12);a.set_xticks([-40,-30,-20,-10,0,10]);a.set_xlabel('Negative favors the walk',labelpad=7)
b=ax([.676,.185,.274,.226],'D    CPU time from observations','Median milliseconds for fitting and 1,024 queries','x')
keys=['noise2','phase','walk','host','phase_host'];labels=['Random-phase expansion','Exact phase law','Exact walk law','Build walk gates*','Build phase gates*']
tim=[r for r in study.read('times.json')['timings'] if not r['case'].startswith('sign')]
for i,key in enumerate(keys):
    v=np.median([np.median(r['ms'][key]) for r in tim]);b.barh(i,v,height=.57,color=teal if i==0 else steel if i<3 else '#c66c46')
    b.text(v+.55,i,'%.2f'%v,va='center',fontsize=10.1)
b.set_ylim(4.55,-.6);b.set_xlim(0,36.8);b.set_xticks([0,10,20,30]);b.set_yticks(range(len(keys)),labels);b.set_xlabel('Milliseconds',labelpad=7)
fig.text(.05,.077,'A   Ideal probabilities at larger angles than the estimator.  B   Single-thread execution on a fixed input.  C   Nominal paired 95% intervals on 576 ordinary datasets.',color=steel,fontsize=10.1)
fig.text(.05,.046,'D   *Host times exclude transfer, quantum execution and hardware readout. The exact probability laws were evaluated on a CPU.',color=steel,fontsize=10.1)
fig.savefig('overlapping_cuts.png',dpi=180)
