"""Plot paired accuracy intervals and direct readout predictions from the supplied circuits."""
import sys, json,numpy as np, matplotlib.pyplot as plt
from study import read,interval
from witness import matrices,decompose,program,F
rows=read('test_sample.json')
ink='#142D45';gray='#496071';teal='#007765';orange='#B34A27';blue='#385F91';grid='#D7E3EB'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11.6})
fig=plt.figure(figsize=(14.6,7.1))
fig.text(.04,.925,'The three-body signal is measurable in simulation, but the classical gradient wins',size=17.6,weight='bold')
fig.text(.04,.866,'A three-qubit diagnostic tests the interaction. A separate study measures estimation error on 576 fresh datasets.',size=12.2)
fig.text(.04,.775,'A    Response of the three-qubit correlation',size=14,weight='bold')
fig.text(.526,.775,'B    Mean change in Hellinger distance',size=14,weight='bold')
a=fig.add_axes([.095,.243,.342,.438]);b=fig.add_axes([.693,.243,.253,.438])
for ax in (a,b):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
a.grid(axis='y',color=grid,lw=.9);b.grid(axis='x',color=grid,lw=.9)
a.set(xlim=(-.013,.272),ylim=(-.008,.21),xticks=[0,.0625,.125,.25],xticklabels=['0','1/16','1/8','1/4'],yticks=[0,.05,.10,.15,.20])
a.set_xlabel('Pulse size',labelpad=13)
a.set_ylabel('Central difference slope',labelpad=6)
for tag,K,col in zip(['Three-body','Two-body'],matrices(),[teal,blue]):
    co=decompose(K);X=[.0625,.125,.25];m=[];err=[]
    for t in X:
        p,q=[program(co,e*t)[1] for e in [1,-1]]
        m.append(F@(p-q)/(2*t));err.append(np.sqrt((F**2@(p+q)-(F@p)**2-(F@q)**2)/10000)/(2*t))
    a.errorbar(X,m,yerr=err,color=col,lw=2.25,fmt='o-',capsize=5,ms=6.5)
    zero=.16332001 if tag=='Three-body' else 0.
    a.plot([0,X[0]],[zero,m[0]],ls=':',color=col,lw=1.6)
    a.plot(0,zero,'o',color=col,ms=5)
    a.text(.158,.184 if tag=='Three-body' else .038,tag,color=col,weight='bold')
b.set(xlim=(-201,126),ylim=(-.60,4.57),xticks=[-200,-150,-100,-50,0,50,100],yticks=[4,3,2,1,0],yticklabels=['Starting pilot','Fixed product control','Matched two-body','Classical root blend','Prior classical gradient'])
b.axvline(0,color=ink,lw=1.35)
for y,k in zip(range(4,-1,-1),['pilot','product','two','blend','prior_tangent']):
    v,lo,hi=interval(rows if k!='two' else read('compare.json'),'three',k)*1.e6
    col=teal if v<0 else orange
    b.plot([lo,hi],[y,y],color=col,lw=3.2);b.scatter(v,y,s=62,color=col,zorder=3)
    b.text((lo-11 if y in (2,3) else hi+10),y,f'{v:+.2f}' if abs(v)<10 else f'{v:+.1f}',ha='right' if y in (2,3) else 'left',va='center',color=col,size=11.3,weight='bold')
b.text(-189,4.41,'Lower error',color=teal,fontsize=10.7)
b.text(10,4.41,'Higher error',color=orange,fontsize=10.7)
b.set_xlabel('Three-body minus control in millionths of H',labelpad=13,fontsize=11)
fig.text(.04,.107,'A    Ideal predictions with one standard error for 10,000 shots per sign. Dotted segments connect to the analytic zero-pulse limit.',size=11.2,c=gray)
fig.text(.04,.055,'B    Paired 95% intervals for exact probabilities. A negative difference favors the three-body estimator.',size=11.2,c=gray)
fig.savefig('preview.png' if '--preview' in sys.argv else 'three_body_results.png',dpi=88 if '--preview' in sys.argv else 180)
