"""Leading transport response for the interleaved circuit.
The positive sine continuation is a calibrated surrogate only at weak exchange.
This standalone calculation does not use training data or fit a target density."""
from ip_moments import stages, sectors
import numpy as np, math, json, sys
from pathlib import Path

def rates(m,a,K,phi,u=0.,b=1):
    """Precompute exterior-conditioned random exchange rates in chain order."""
    z=np.zeros(2*m-1,complex)
    for r in range(K):
        for i,alpha in stages(m,1.,r,u,b):
            z[i]+=alpha*np.exp(1j*phi*r)
    return np.sin(2*a*abs(z))**2*np.sin(phi/2)**2

def exact(m,a,K,phi,u=0.,b=1):
    """Direct conditional probabilities in *chain* order for small reference grids."""
    D=4**m
    P=np.zeros((D,D))
    for labels,energy,A,pairs in sectors(m):
        phase=np.exp(1j*phi*energy)
        U=np.eye(len(labels),dtype=complex)
        def rotate(i,theta):
            ii,jj=pairs[i]
            c,s=math.cos(theta),math.sin(theta)
            x,y=U[ii],U[jj]
            U[ii]=c*x+s*y
            U[jj]=c*y-s*x
        for r in range(K):
            gates=stages(m,a,r,u,b)
            for i,t in gates:rotate(i,t)
            U*=phase[:,None]
            for i,t in reversed(gates):rotate(i,-t)
        P[np.ix_(labels,labels)]=abs(U)**2
    return P

def local(m,a,K,phi,u=0.,b=1):
    """Exhaustive column probabilities, only for small numerical tests."""
    w=rates(m,a,K,phi,u,b)
    D=4**m; labels=np.arange(D)
    out=np.zeros((D,D))
    for order in [range(2*m-1),reversed(range(2*m-1))]:
        T=np.eye(D)
        for i in order:
            low=(labels<<1)>>i
            pick=(low>>1&3==1)&((low^(low>>3))&1==1)
            x=labels[pick];y=x^(3<<i)
            v=w[i]*(T[y]-T[x])
            T[x]+=v
            T[y]-=v
        out+=.5*T
    return out

def draw(m,a,K,phi,X,Y,seed,u=0.,b=1):
    """Simulate the randomized local rule. Input/output use packed row address order."""
    if m>30 or m%b or b<1:raise ValueError('Use 1..30 address bits divisible by bits per coordinate')
    pos=np.array([b*(i%(m//b))+i//(m//b) for i in range(m)])
    rng=np.random.default_rng(seed)
    X,Y=np.asarray(X,dtype=np.int64),np.asarray(Y,dtype=np.int64)
    assert X.ndim==1 and X.shape==Y.shape and X.min()>=0 and X.max()<2**m and Y.min()>=0 and Y.max()<2**m
    w=rates(m,a,K,phi,u,b)
    z=sum((((X>>j)&1)+2*((Y>>j)&1))<<(2*i+1) for i,j in enumerate(pos))
    reverse=rng.integers(2,size=len(X))
    for choice in (0,1):
        p=reverse==choice
        v=z[p]
        for i in range(2*m-1)[::1-2*choice]:
            low=v>>i
            pick=((low>>1^low>>2)&1==1)&((low^low>>3)&1==1)
            v[pick&(rng.random(len(v))<w[i])]^=6<<i
        z[p]=v
    return sum(((z>>(2*i+1))&1)<<j for i,j in enumerate(pos))

def check():
    samples=[]
    m=3
    for K in (2,3,6):
        for phi in (math.pi,math.pi/2):
            last=None
            for a in (.02,.01,.005,.0025):
                P=exact(m,a,K,phi)
                T=local(m,a,K,phi)
                assert abs(P.sum(0)-1).max()<1.e-12 and abs(T.sum(0)-1).max()<1.e-12
                tv=float(.5*abs(P-T).sum(0).max())
                ratio=last/tv if last else None
                print('K %d phase %.6g angle %.6g worst joint TV %.9g ratio %s'%
                    (K,phi,a,tv,'-' if ratio is None else '%.6g'%ratio))
                samples.append(dict(K=K,phi=phi,a=a,tv=tv,ratio=ratio))
                last=tv
            assert 15.8<ratio<16.2
    # Distribution-level test of the packed-row vector sampler.
    K=3;phi=math.pi/2;a=.24;x=3;xp=4
    S=100000
    z=draw(m,a,K,phi,np.full(S,x),np.full(S,xp),440919)
    label=sum((((x>>i)&1)+2*((xp>>i)&1))<<(2*i) for i in range(m))
    y=np.arange(4**m);A=sum(((y>>(2*i))&1)<<i for i in range(m))
    q=np.bincount(A,weights=local(m,a,K,phi)[:,label],minlength=2**m)
    diff=float(np.max(abs(np.bincount(z,minlength=2**m)/len(z)-q)))
    assert diff<.01
    print('Local sampler maximum A cell error',diff,'with',S,'draws')
    return dict(all_cases=samples,max_sampling_error=diff)

if __name__=='__main__':
    p=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:print(p.read_text())
    else:
        data=check()
        if '--save' in sys.argv:p.write_text(json.dumps(data,indent=2)+'\n')
        else:
            ref=json.loads(p.read_text())
            for row,old in zip(data['all_cases'],ref['all_cases'],strict=True):
                np.testing.assert_allclose(row['tv'],old['tv'],atol=1e-13,rtol=1e-8)
