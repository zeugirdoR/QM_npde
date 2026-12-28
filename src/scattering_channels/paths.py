"""Classical simulations with no dense grid, and a certified pulse expansion."""
from math import sqrt,cos,sin,log,pi

from collections import Counter
import numpy as np
from scipy.special import logsumexp
import channels as ch

def choose_time(rows,B):
    """Exactly the same validation score as in the dense heat selection, up to roundoff."""
    n,d=rows.shape;a=3*n//4
    lm=-d*log(B)
    best=None
    # Scalar pair distances suffice to obtain product kernel values on held-out rows.
    C=np.zeros((B//2+1,n-a,a),np.int32)
    for j in range(d):
        z=(rows[a:,j,None]-rows[None,:a,j])%B
        z=np.minimum(z,B-z)
        for k in range(len(C)):C[k]+=(z==k)
    for t in ch.TIMES:
        if t==0:
            with np.errstate(divide='ignore'):lp=np.log(np.mean(C[0]==d,axis=1))
        else:
            h=ch.local(B,t)[:len(C),0]**2
            with np.errstate(divide='ignore'):lh=np.log(h)
            q=sum(C[k]*lh[k] if np.isfinite(lh[k]) else np.where(C[k]>0,-np.inf,0.) for k in range(len(C)))
            lp=logsumexp(q,axis=1)-log(a)
        v=float(-np.logaddexp(log(.999)+lp,log(.001)+lm).mean())
        if best is None or v<best[0]:best=(v,t)
    return best[1]
def sparse_fit(rows,B):
    n,d=rows.shape
    if n<4 or np.min(rows)<0 or np.max(rows)>=B:raise ValueError('Use at least four valid integer rows')
    t=choose_time(rows,B)
    r=ch.correlations((rows+.5)/B,B)
    return t,ch.edges(r,min(1.,sqrt(B**d/n)))

def paths(ops,k):
    # Dictionary keyed by feature bit sets. sum the exact signed weights up to k flips.
    p=[{0:1.}]+[{} for _ in range(k)]
    tail=np.zeros(k+2);tail[0]=1
    for i,j,v in ops:
        a=cos(v);b=sin(v);flip=(1<<i)|(1<<j)
        for r in reversed(range(1,k+1)):
            c={x:a*w for x,w in p[r].items()}
            for x,w in p[r-1].items():
                ix=x^flip;c[ix]=c.get(ix,0.)+(-b if x>>i&1 else b)*w
            p[r]=c
        p[0][0]*=a

        tail[-1]=tail[-1]*(abs(a)+abs(b))+tail[-2]*abs(b)
        tail[1:-1]=tail[1:-1]*abs(a)+tail[:-2]*abs(b)
        tail[0]*=abs(a)
    z=Counter()
    for a in p:z.update(a)
    norm=sqrt(sum(w*w for w in z.values()))
    if norm==0:return {0:1.},1.
    # The normalised approximation lies on a ray whose distance from the true unit vector is <= tail.
    e=tail[-1];bound=1. if e>=1 else e/sqrt(1.+sqrt(1.-e*e))
    return {x:w/norm for x,w in z.items() if w!=0},bound

def draw(z,t,B,d,draws,seed=91):
    """Sample the displacement using orthogonal suffixes. No proposals are discarded."""
    rng=np.random.default_rng(seed);U=ch.local(B,t)
    if d>63:raise ValueError('This vectorized example uses signed 64-bit labels.')
    label=np.array(sorted(z),np.int64)
    data=np.array([z[i] for i in label])
    out=np.empty((draws,d),int)
    for k in range(draws):
        x=label;a=data
        for i in range(d):
            b=x>>1;keep=np.r_[True,b[1:]!=b[:-1]];idx=np.flatnonzero(keep)
            # The four entries in the Gram matrix give all B conditional probabilities.
            t0=np.add.reduceat(np.where(x&1,0.,a),idx)
            t1=np.add.reduceat(np.where(x&1,a,0.),idx)
            G=np.array([[t0@t0,t0@t1],[t0@t1,t1@t1]])
            prob=((U@G)*U).sum(1).clip(min=0)
            j=rng.choice(B,p=prob/prob.sum());out[k,i]=j
            a=(U[j,0]*t0+U[j,1]*t1)/sqrt(prob[j])
            x=b[idx]
            assert abs(a@a-1)<1.e-8
    return out

def sample(rows,B,order=2,draws=256,seed=5914):
    n,d=rows.shape
    time,ops=sparse_fit(rows,B);z,bound=paths(ops,order)
    rng=np.random.default_rng(seed+1)
    return (rows[rng.integers(n,size=draws)]+draw(z,time,B,d,draws,seed))%B,bound
def full(z,d):
    a=np.zeros(1<<d)
    for k,w in z.items():a[k]=w
    return a
def check():
    import check as ck
    from roots import Grid
    rng=np.random.default_rng(91119);num=0
    for d in (2,3,4,5,6):
        g=Grid(d,2)
        for _ in range(6):
            a=rng.integers(4,size=(80,d))
            t,ops=sparse_fit(a,4);t2,ops2=ch.estimate(g,(a+.5)/4,info_only=True)
            assert t==t2 and ops==ops2
            true=ch.kernel(g,t,ops).ravel()
            for k in (0,1,2,3,len(ops)):
                z,b=paths(ops,k);mass=ch.expand(g,full(z,d),t).ravel()
                assert ck.h(mass,true)<=b+2.e-12
                num+=1
            assert b==0
    t=.125;ops=[(0,1,.52),(0,2,.31),(1,2,.38)]
    g=Grid(3,2);z,_=paths(ops,3)
    u=draw(z,t,4,3,12000);p=np.bincount((u@np.array([1,4,16])),minlength=64)/len(u)
    h=ck.h(p,ch.kernel(g,t,ops).ravel());assert h<.05
    print('checked',num,'truncations. H of 12000 conditional sampler draws from exact law',h)
if __name__=='__main__':check()
