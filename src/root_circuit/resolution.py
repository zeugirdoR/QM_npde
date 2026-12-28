"""Six-way dependence stress test, paired on the benchmark training sets.
The extra classical baseline is a diagnostic added after the main experiment.
"""
import numpy as np
from math import sqrt
import json
from pathlib import Path
from roots import Grid,fit,fwht,target,validation_loss
from tasks import draw
from baselines import walsh
g=Grid(6,2)
N=65536
def integral(n):
    # For the density depending only on x_6 - sum_{j<6} x_j, integrate
    # each harmonic over the six coordinates. np.sinc includes pi.
    f=np.sqrt(1+.85*np.cos(2*np.pi*np.arange(n)/n))
    c=np.fft.rfft(f).real/n
    cells=np.arange(g.M)[:,None]
    centers=(((cells>>(np.arange(g.d)*g.bits))&(g.B-1))+.5)/g.B
    delta=centers[:,-1]-centers[:,:-1].sum(axis=1)
    k=np.arange(1,65)
    return (c[0]+2*np.cos(2*np.pi*delta[:,None]*k)@(c[k]*np.sinc(k/g.B)**g.d))/sqrt(g.M)

def richer_walsh(X):
    # Same input and validation split, using a finer menu of cutoffs.
    n,v,total=g.split(X)
    def path(counts):
        w=fwht(target(counts))
        order=np.argsort(-abs(w))
        for l in sorted(set([1<<k for k in range(g.m+1)]+[3<<k for k in range(g.m-1)])):
            kept=order[:l];z=np.zeros_like(w);z[kept]=w[kept]
            y=np.maximum(fwht(z),0.)
            yield y*y/(y@y)
    choice=int(np.argmin([validation_loss(p,v) for p in path(n)]))
    return next(p for i,p in enumerate(path(total)) if i==choice)

def run():
    a=integral(4096)
    assert np.max(abs(a-integral(16384)))<1e-14
    print('Joint law Fourier integral, oracle H',sqrt(1-np.linalg.norm(a)))
    ns=[65536,262144,1048576,4194304,8388608,16777216,33554432,67108864]
    rows=[]
    rng=np.random.default_rng(112217)
    for rep in range(16):
        X=draw('joint',g,N,np.random.default_rng(1300000+N+rep*20))
        ps,gates,_=fit(g,X,check=True)
        p=ps**2
        hs=[sqrt(1-a@v) for v in (np.sqrt(walsh(g,X)),np.sqrt(richer_walsh(X)),ps)]
        for S in ns:
            y=rng.multinomial(S,p/p.sum(),size=48)
            assert np.all(y.sum(axis=1)==S)
            hs.append(np.sqrt(1-np.sqrt(y/S)@a).mean())
        rows.append(hs)
    table=np.asarray(rows)
    print('Means over 16 independent data sets, 48 readout repeats per S per data set')
    print('Method / shots, H, paired difference to Walsh, paired SE, difference to denser Walsh')
    for key,col in zip(['Walsh','denser Walsh','exact model']+ns,table.T):
        d=col-table[:,0]
        print(key,'%.9f %.9f %.9f %.9f'%(col.mean(),d.mean(),d.std(ddof=1)/4,(col-table[:,1]).mean()))
    print('H is ordinary Hellinger distance, re-estimated by one-dimensional Fourier integration.')
    Path('resolution_trials.json').write_text(json.dumps(dict(shot_sizes=ns,rows=rows)))
if __name__=='__main__':run()
