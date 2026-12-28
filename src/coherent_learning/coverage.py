"""Calculate exact expected H of the finite-capacity estimator over all returned subsets."""
import json,time
import numpy as np
from math import comb
from itertools import combinations
from pathlib import Path
import gates,search,memory

def estimate(G,z):
    # G is a phase matrix with one column per returned direction.
    return 1.+2*(((-1j)**G)@z).real/max(1.,2*abs(z).sum())

def loss(P,G,z,dist):
    s=len(z);M=len(P)
    avg=0.;sq=0.;mixture=np.zeros(M);mass=0.
    for j in range(min(len(dist)-1,s)+1):
        for idx in combinations(range(s),j):
            a=dist[j]/comb(s,j)
            q=estimate(G[:,list(idx)],z[list(idx)])/M
            assert abs(q.sum()-1)<1.e-11 and q.min()>-1.e-12
            h=search.H(P,q.clip(min=0.));avg+=a*h;sq+=a*h*h;mixture+=a*q;mass+=a
    assert abs(mass-1)<1e-10
    return [avg,sq,search.H(P,mixture.clip(min=0.)),search.H(P,(estimate(G,z)/M).clip(min=0.))]
def small(seed):
    # Recreate the original observation matrix and calculate exact risks from all parity patterns.
    rng=np.random.default_rng(seed);n=16384;d=10
    true=np.array([0,1,2,4])
    i=np.arange(32);Y=np.c_[i%4,((i%4)[:,None]-2*((i[:,None]>>np.arange(2,5))&1))%4]
    T=(1+.2*((1j**Y).real.sum(1)))/32
    x=rng.integers(4,size=(n,d));idx=rng.choice(32,n,p=T)
    x[:,1:4]=(x[:,1:4]&2)+((idx[:,None]>>np.arange(2,5))&1)
    x[:,0]=(idx%4-x[:,1:].sum(1))%4
    X=(x+rng.random(x.shape))/4
    ids,hist,W,t,_=search.fit(X)
    assert np.array_equal(ids,true) # verified for all saved seeds, never skip a trial
    z=hist@(1j**np.arange(4))
    return loss(T,Y,z,memory.sizes(512,len(ids))),X,loss(T,Y,z,np.array([1-W,W]))
def single(d,seed):
    X,b,p=search.single(seed,d)
    ids,hist,W,t,j=search.fit(X);assert np.array_equal(ids,[b])
    z=hist@(1j**np.arange(4))
    G=np.arange(4)[:,None]
    return loss(p,G,z,memory.sizes(1<<(d-1),1)),X,loss(p,G,z,np.array([1-W,W]))
def classical(X,seed):
    d=X.shape[1];query=np.random.default_rng(seed+231).random((1024,d))
    elapsed=[]
    for j in range(3):
        start=time.perf_counter_ns()
        ids,hist,_,_,_=search.fit(X)
        z=hist@(1j**np.arange(4));A=np.stack([search.direction(i,d) for i in ids])
        G=((4*query).astype(int)@A.T)&3
        q=estimate(G,z)
        elapsed.append((time.perf_counter_ns()-start)*1.e-6)
        assert q.shape==(1024,) and q.min()>-1.e-12
    return elapsed
def summarize(rows):
    for d in (6,12,18,20,10):
        z=[x for x in rows if x['d']==d];D=1<<(d-1)
        sched=gates.schedule(D);n=16384 if d==10 else 1024
        J=sum(2*t+1 for t in sched)
        print('d',d,'N',n,'ntrials',len(z),'4-stage vs 1-stage H, H2, H(mixture), Walsh H',flush=True)
        for key in ('four','one'):print(key,np.mean([u[key] for u in z],axis=0))
        print('median CPU ms for Walsh + density queries',np.median(np.median([u['timing'] for u in z],axis=1)))
        print('scans',J,'row steps',n*J,'ccx for signed sums',2*(2*n).bit_length()**2*n*J)
def main(read=False):
    a=json.loads(Path('search.json').read_text());ls=[]
    if read:ls=json.loads(Path('coverage.json').read_text())
    else:
        for r in a['single']+a['multi']:
            d=r.get('d',10)
            v,X,one=small(r['seed']) if d==10 else single(d,r['seed'])
            if d==10:assert abs(v[-1]-r['classical'])<1.e-10
            ls.append(dict(seed=r['seed'],d=d,four=v,one=one,timing=classical(X,r['seed'])))
        Path('coverage.json').write_text(json.dumps(ls,indent=1))
    summarize(ls)
if __name__=='__main__':
    import sys
    main('--read' in sys.argv)
