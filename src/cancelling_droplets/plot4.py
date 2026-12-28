import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,truth,fourth as m,study as sc,eighth
ink='#142e42';steel='#4a6376';teal='#007571';orange='#b34820';blue='#315d98';grid='#d8e1e8'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'xtick.color':steel,'ytick.color':ink,'axes.labelcolor':steel,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titlesize':13,'axes.titleweight':'bold','font.size':10.5})
fig=plt.figure(figsize=(14,8.7),facecolor='white')
fig.text(.042,.95,'Higher-order interference survives, but retuned dephasing wins on mean H',size=18.2,weight='bold')
fig.text(.042,.902,'576 paired fits across six multivariate families. The lower Hellinger distance is better.',size=12,color=steel)
def panel(rect,title,desc,axis='x'):
    ax=fig.add_axes(rect);ax.set_title(title,loc='left',pad=30);ax.text(0,1.055,desc,transform=ax.transAxes,fontsize=10,color=steel)
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=6);ax.grid(axis=axis,lw=.8,color=grid);return ax
ax=panel([.099,.575,.344,.217],'A   Cancellation verified','Change from the input law on a two-variable example','y')
f=m.learn(truth.data('curve',m.Grid(2,2),96,439901),2)
ts=np.geomspace(.04,.32,10)
for k,col,label in [(4,teal,'Nested loop'),(8,blue,'Equal orientations')]:
    y=np.array([.5*sum(abs((f.law(t) if k==4 else eighth.even(f,t))-f.s**2)) for t in ts])
    lead=8*f.s*f.tangent if k==4 else eighth.response(f)
    ax.loglog(ts,.5*sum(abs(lead))*ts**k,ls='--',color=col,lw=1.4)
    ax.loglog(ts,y,'o-',color=col,lw=1.9,ms=4.5,label=label)
ax.set_xticks([.04,.08,.16,.32],['0.04','0.08','0.16','0.32']);ax.set_yticks([1e-12,1e-9,1e-6,1e-3])
ax.set_ylabel('Total variation');ax.set_xlabel('Pulse angle in radians • dashed lines show leading powers')
ax.minorticks_off();ax.text(.052,3.8e-4,'Fourth order',color=teal,fontsize=10,weight='bold')
ax.text(.118,1.1e-10,'Eighth order',color=blue,fontsize=10,weight='bold')
rows=sc.read('results4.json')
for z,v in zip(rows,sc.read('eighth.json')):
    assert v['seed']==z['seed'];z['res']['eighth']=v['res']['eighth']
ax=panel([.619,.575,.337,.217],'B   Which method won?','Nested H minus comparator H, in millionths')
keys=['gradient','eighth','short','dephased','cubic','previous']
def errplot(ax,intervals,labels):
    ax.axvline(0,color=steel,lw=1)
    for i,(c,l,u) in enumerate(intervals):
        color=teal if u<0 else orange if l>0 else steel
        ax.errorbar(c,i,xerr=[[c-l],[u-c]],color=color,capsize=3,fmt='o',ms=6,lw=2)
    ax.set_yticks(np.arange(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5)
errplot(ax,[1e6*sc.interval(rows,'strict',k) for k in keys],['Starting estimate','Eighth-order mix','Short loop','Retuned dephasing','Classical cubic','Earlier circuit'])
ax.set_xlim(-62,88);ax.set_xlabel('Negative favors the nested loop')
ax=panel([.099,.165,.344,.223],'C   One family changes the squared risk','Nested H² minus classical cubic H², in millionths')
for z in rows:
    for k in ('strict','cubic'):z['res'][k+'2']=z['res'][k]**2
groups=[[z for z in rows if z['case']==n] for n,d,b in truth.CASES]+[rows]
errplot(ax,[1e6*sc.interval(z,'strict2','cubic2') for z in groups],['Ridge','Chain','Mixture','Six-way','Blocks','Bent chain','Mean'])
ax.set_xlabel('Negative favors the nested loop');ax.set_xlim(-290,65)
ax=panel([.619,.165,.337,.223],'D   CPU time for 1,024 queries','Raw observations through density queries, median ms')
times=sc.read('runtime4.json')
keys=['dual','cubic','cached','short','strict','host']
vals=[np.median([np.median(r['times'][k]) for r in times]) for k in keys]
ax.barh(range(6),vals,height=.62,color=[teal,teal,'#bc826c',blue,blue,orange])
ax.set_yticks(range(6),['Classical shrinkage','Classical cubic','Cached host','Short simulation','Nested simulation','Nested host'])
for i,x in enumerate(vals):ax.text(x+.4,i,f'{x:.2f}',va='center',size=9.5)
ax.set_xlim(0,34);ax.set_xticks([0,5,10,15,20,25,30]);ax.invert_yaxis();ax.set_xlabel('Host timings exclude quantum execution and data transfer')
fig.text(.041,.049,'Error bars are nominal paired 95% intervals. Panel A uses ideal probabilities. All circuit results are simulations.',color=steel,fontsize=10.4)
fig.savefig('cancellation_results.png',dpi=165);fig.savefig('preview.png',dpi=85)
