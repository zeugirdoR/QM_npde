"""Fresh tests with random complex phases and unknown model size. No discarded trials."""
import math, json
from pathlib import Path
import numpy as np
import search,coverage,memory
N=16384;d=10;D=1<<(d-1);M=4*D
u=np.arange(M)
V=((u[:,None]%D)>>np.arange(d-1))&1
phase=u//D
def features(ids):
    return (phase[:,None]-2*V@((ids[:,None]>>np.arange(d-1))&1).T)%4
def run(s,seed):
    rng=np.random.default_rng(seed);true=np.sort(rng.choice(D,s,replace=False))
    mu=.4/max(s,1)*np.exp(2j*np.pi*rng.random(s))
    P=coverage.estimate(features(true),mu)/M
    assert abs(P.sum()-1.)<1e-12 and min(P)>0
    pick=rng.choice(M,N,p=P)
    x=rng.integers(2,size=(N,d));x[:,1:]=2*x[:,1:]+V[pick]
    x[:,0]=(phase[pick]-x[:,1:].sum(1))%4
    assert np.array_equal((x.sum(1)%4)*D+(x[:,1:]%2)@(1<<np.arange(d-1)),pick)
    X=(x+rng.random(x.shape))/4
    ids,hist,W,t,_=search.fit(X);z=hist@(1j**np.arange(4));G=features(ids)
    learned=coverage.loss(P,G,z,memory.sizes(D,len(ids)))
    single=coverage.loss(P,G,z,np.array([1-W,W]))
    return dict(seed=seed,s=s,true=true.tolist(),marks=ids.tolist(),match=bool(np.array_equal(ids,true)),
          four=learned,one=single[0],p_all=float(memory.sizes(D,len(ids))[s]) if s<=4 and np.array_equal(ids,true) else 0.)
def summary(a):
    print('s, correct marked sets / 24, full recovery probability, H one search, H four stages, H Walsh')
    for s in range(6):
        z=[x for x in a if x['s']==s]
        print(s,sum(x['match'] for x in z),np.mean([x['p_all'] for x in z]),np.mean([x['one'] for x in z]),
            np.mean([x['four'][0] for x in z]),np.mean([x['four'][3] for x in z]))
if __name__=='__main__':
    import sys
    if '--read' in sys.argv:a=json.loads(Path('holdout.json').read_text())
    else:
        a=[run(s,576541201+100*s+j) for s in range(6) for j in range(24)]
        Path('holdout.json').write_text(json.dumps(a,indent=1))
    summary(a)
