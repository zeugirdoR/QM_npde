"""Reproduce quoted finite comparisons and two-dimensional noise frontier."""
from risk import *
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'matplotlib_tmp'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def summary():
    print('Suppression, added loss, variance ceiling, N, K, angular parameter D (0=both), upper, lower, gap')
    for S,loss in [(10,0),(10,.02),(10,.05),(4.78,0)]:
        qd=10**(-S/10)*(1-loss)+loss
        v=qd/1.8
        for N,sc in [(100000,False),(1000000,False),(1000000,True),(10000000,True),(10000000,False)]:
            K,D,U,C,gap=check(N,v,sc)
            print(f'{S:.2f} {loss:.2f} {v:.8f} {N:>9} {K:6.3f} {D:6.3f} {U:.10f} {C:.10f} {100*gap:7.3f}%')
            if S==10 and loss==.02 and ((N==10**6 and not sc) or (N==10**7 and sc)):
                print(upper(N,v,K,D,8192,True))
                assert upper(N,v,K,D,16384)<U<C
    for N,sc in [(10**6,False),(10**7,True)]:
        low=lower(N)[1]
        t=frontier(N,sc)
        print('N, scalar?, threshold/extra loss from 10 dB, detector dB',N,sc,t,(1.8*t-.1)/.9,-10*np.log10(1.8*t))
        # Independently check each integral by a simple loose endpoint sum.
        for v in [.1/1.8,.118/1.8,.145/1.8]:
            K,D,U,C,gap=check(N,v,sc)
            assert upper(N,v,K,D,32768)<=U
def plot():
    F,ax=plt.subplots(figsize=(9.6,4.45))
    color='#006c63';blue='#234e78'; rust='#aa4f29';ink='#17394e'
    vals=np.linspace(5,11.5,75)
    for N,sc,clr,name in [(10**6,False,color,'Both outputs, 1 million slots'),(10**7,True,blue,'One projection, 10 million slots')]:
        Y=[]
        for db in vals:
            v=10**(-db/10)/1.8
            K,D=design(N,v,sc)
            Y.append(upper(N,v,K,D)/lower(N)[1])
        ax.plot(vals,Y,label=name,lw=2.5,c=clr)
        for Q in [.1,.118,.145]:
            v=Q/1.8
            K,D=design(N,v,sc)
            ax.plot(-10*np.log10(Q),upper(N,v,K,D)/lower(N)[1],marker='o',mec='white',mew=1,ms=7.5,c=clr)
    ax.axhspan(.44,1,color='#e6f4f0',zorder=-1)
    ax.axhline(1,c=ink,lw=1.,ls='--')
    for Q,txt in [(.1,'10 dB'),(.118,'+2% loss'),(.145,'+5% loss')]:
        loc=-10*np.log10(Q)
        ax.axvline(loc,c='#758b94',lw=.8,ls=':',zorder=-.5)
        ax.text(loc,1.565,txt,ha='center',va='bottom',fontsize=9,color=ink)
    ax.text(5.1,.93,'Quantum bound is lower',c=color,fontsize=10,weight='bold')
    ax.text(5.1,1.035,'Bounds overlap',c=rust,fontsize=10,weight='bold')
    ax.set_ylim(.46,1.64); ax.set_xlim(5,11.5)
    ax.set_ylabel('Quantum upper bound / classical lower bound',fontsize=10,c=ink)
    ax.set_xlabel('Measured suppression after extra loss (dB)',fontsize=11,c=ink,labelpad=7)
    ax.grid(axis='y',alpha=.16)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#a9b8bc')
    ax.tick_params(colors=ink)
    ax.legend(frameon=False,loc='lower left',fontsize=10,labelcolor=ink)
    plt.tight_layout()
    F.savefig('margin.png',dpi=190,bbox_inches='tight',pad_inches=.04)
if __name__=='__main__':
    summary()
    plot()
