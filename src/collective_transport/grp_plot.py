from grp_summary import *
from grp_time import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
ink='#132f43';sub='#496277';red='#b8431d';teal='#007970';blue='#34599a';gray='#697c89';grid='#d9e2e5'
w=rows('balanced');t=[r for r in read('time')['rows'] if not r['iid']]
assert len(w)==240 and len(t)==30
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'xtick.color':sub,'ytick.color':sub})
fig=plt.figure(figsize=(13,6.2),facecolor='white')
def note(x,y,s,sz=10.5,c=sub,bold=False,**kw):fig.text(x,y,s,fontsize=sz,color=c,weight='bold' if bold else 'normal',**kw)
note(.033,.917,'Eight rows improved the coherent estimate. Full dephasing still did better.',18,ink,True)
note(.033,.856,'240 held-out datasets   /   4,096 cells   /   65,536 row labels per fit   /   All outcomes included',11)
note(.033,.765,'A   Mean Hellinger distance by group size',12,ink,True)
note(.523,.765,'B   Median time to fit and answer 1,024 queries',12,ink,True)
a=fig.add_axes([.092,.24,.354,.418]);b=fig.add_axes([.667,.24,.26,.418])
for key,col,label,x in [('coh',red,'Coherent',.036),('mid',blue,'Midpoint dephasing',.164),('deph',teal,'Full dephasing',.34)]:
    note(x,.696,'●  '+label,9.7,col)
    vals=[avg(w,key+str(k)) for k in [2,4,8]]
    a.plot(range(3),vals,marker='o',color=col,lw=2.2,ms=6)
a.set_xticks(range(3),['2','4','8']);a.set_xlabel('Rows measured together',labelpad=9)
a.set_yticks([.298,.300,.302,.304,.306]);a.set_ylim(.2971,.3065);a.set_xlim(-.20,2.2)
a.grid(axis='y',lw=.7,color=grid);a.set_axisbelow(True)
note(.523,.696,'Single-thread CPU milliseconds, logarithmic scale',9.7,sub)
info=[('coh8','Coherent, 8',red),('coh4','Coherent, 4',red),('coh2','Coherent, 2',red),('mid8','Midpoint, 8',blue),('deph8','Full dephasing, 8',teal),('perm','Random shuffle, 8',gray),('pair','Random swaps, 2',gray),('spectral','Spectral shrinkage',gray),('pilot','Classical pilot',gray)]
vals=[median(t,k) for k,_,_ in info]
b.set_xscale('log');b.set_xlim(.85,10**np.ceil(np.log10(max(vals)*1.6)));b.set_ylim(-.55,len(vals)-.45)
b.set_xticks([1,3,10,30,100,300],['1','3','10','30','100','300']);b.xaxis.set_minor_locator(NullLocator())
for i,((key,label,col),v) in enumerate(zip(info,vals)):
    j=len(vals)-1-i
    b.plot([.85,v],[j,j],color=col,lw=2,alpha=.45);b.scatter(v,j,color=col,s=34)
    b.annotate('%.2f'%v,(v,j),xytext=(7,0),textcoords='offset points',va='center',fontsize=9.4,color=ink)
b.set_yticks(range(len(vals)),[label for k,label,c in info][::-1]);b.spines['left'].set_visible(False)
b.set_xlabel('Elapsed time (ms)',labelpad=9);b.grid(axis='x',color=grid,lw=.6);b.set_axisbelow(True)
for ax in (a,b):ax.tick_params(length=0,pad=6)
note(.033,.086,'A   Each method was tuned separately on development data. Lower Hellinger distance means better agreement with the generating density.',9.75)
note(.033,.039,'B   Times cover 30 datasets. The coherent method ran in an ideal classical simulator. Quantum hardware was not timed.',9.75)
fig.savefig('collective_transport.png',dpi=175)
