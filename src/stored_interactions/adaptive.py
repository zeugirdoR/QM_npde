"""One-pass statistics and ideal circuit output distributions. Complete signed-mode learner."""
import math
import numpy as np
from roots import fwht
from dataclasses import dataclass

def bins(X,B=4):
    if X.ndim!=2 or not np.all((X>=0)&(X<1)):raise ValueError("Invalid observations")
    return (X*B).astype(np.int64)

def signed_summary(X):
    n,d=X.shape;D=1<<(d-1)
    A=np.zeros(D,complex)
    for i in range(0,n,2048):
        x=bins(X[i:i+2048])
        key=(x[:,1:]&1)@(1<<np.arange(d-1));phase=x.sum(1)&3
        np.add.at(A,key,np.array([1.,1j,-1.,-1j])[phase])
    return A

def stream(rows,d):
    A={}
    for x in rows:
        key=sum((int(x[j])&1)<<(j-1) for j in range(1,d))
        A[key]=A.get(key,0)+1j**(int(sum(x))%4)
    return {i:z for i,z in A.items() if z}

def direction(ids,d):
    return np.c_[np.ones(len(ids),int),1-2*((ids[:,None]>>np.arange(d-1))&1)]

def estimate(G,z):
    return 1+2*(((-1j)**G)@z).real/max(1.,2*abs(z).sum())
def query(X,ids,z):
    return estimate((bins(X)@direction(ids,X.shape[1]).T)&3,z)

def threshold(N,D,alpha=.01):
    return 2*math.sqrt(math.log(4*D/alpha)/N)
def budget(S,tau,D,n,delta=.01):
    L=min(D,math.floor(S/tau**2))
    if L<1:return 0,0,0
    T=math.ceil(8*S/tau**2*math.log(L/delta))
    return T, math.ceil(T*tau**2/(2*S)),math.ceil(2*n*S)
def screen(counts,c,allowed=None):
    mark=counts>=c
    if allowed is not None:mark&=allowed
    return np.flatnonzero(mark)
def direct(z,tau,allowed=None):
    a=abs(z)>=tau
    if allowed is not None:a&=allowed
    ids=np.flatnonzero(a)
    return ids,z[ids]
def law_phase(z,S,idx,theta):
    # All conditional labels at once, first dimension is the measured sign control.
    p=z/np.sqrt(S)
    ref=np.zeros_like(p);ref[idx]=np.exp(1j*theta)/np.sqrt(len(idx))
    return np.stack([abs(p+ref)**2,abs(p-ref)**2])/4
def read(z,S,idx,R,rng):
    # Multinomial marginal includes one outcome for all labels outside the reference.
    # It contributes zero but always counts in the denominator R.
    a=len(idx)
    if a==0:return np.empty(0,complex)
    out=np.zeros(a,complex)
    for u in [1.,1j]:
        v=z[idx]/np.sqrt(S);r=u/np.sqrt(a)
        p=np.r_[abs(v+r)**2/4,abs(v-r)**2/4]
        # Put a largest-probability event last, to avoid roundoff in multinomial.
        p=np.r_[p,max(0.,1.-p.sum())]
        j=int(p.argmax());p[j],p[-1]=p[-1],p[j]
        ct=rng.multinomial(R,p/p.sum());ct[j],ct[-1]=ct[-1],ct[j]
        out+=u*(ct[:a]-ct[a:2*a])*np.sqrt(a*S)/R
    return out
def proposal(z,S,n,tau,rng,allowed=None):
    T,c,R=budget(S,tau,len(z),n)
    if T==0:return np.empty(0,int),0,0
    weights=abs(z)**2/S
    ct=rng.multinomial(T,weights/weights.sum())
    return screen(ct,c,allowed),T,R
def observed(z,S,ids,R,tau,rng):
    w=read(z,S,ids,R,rng);keep=abs(w)>=tau
    return ids[keep],w[keep]

def noise(z,n,rng,alpha=1.,r=0.,eta=1.):
    D=len(z);sigma=math.sqrt(D*(math.exp(-2*r)+(1-eta)/eta))/(alpha*n)
    return z+(sigma/math.sqrt(2.))*(rng.normal(size=D)+1j*rng.normal(size=D))
def H(p,q):
    return float(np.linalg.norm(np.sqrt(p)-np.sqrt(q.clip(min=0.)))/math.sqrt(2.))

def fold(A,bit):
    # Group indexes that differ only in the next input bit.
    B={}
    for k,v in A.items():B[k>>1]=B.get(k>>1,0)+(-v if bit and k&1 else v)
    return {k:x for k,x in B.items() if x}
def energy(A):return sum(x.real**2+x.imag**2 for x in A.values())
def sample_prefix(A,m,rng):
    """Classical sampler for one full Walsh outcome, no rejection or normalization lookups."""
    addr=0
    for j in range(m):
        lo,hi=fold(A,0),fold(A,1);x,y=energy(lo),energy(hi)
        assert x+y==2*energy(A) and x+y>0
        k=int(rng.integers(int(x+y))>=x)
        addr+=k<<j;A=hi if k else lo
    return addr,A[0]
def classical_phase(A,m,idx,theta,rng):
    """Reproduce a phase-readout shot with no full transform. The branch bit is returned last."""
    if rng.integers(2):
        b,v=sample_prefix(A,m,rng)
    else:
        b=int(rng.choice(idx))
        v=sum(x*(-1 if (k&b).bit_count()%2 else 1) for k,x in A.items())
    a=v/np.sqrt(2**m*energy(A))
    r=np.exp(1j*theta)/np.sqrt(len(idx)) if b in idx else 0.
    p0=abs(a+r)**2/(2*(abs(a)**2+abs(r)**2))
    return b,int(rng.random()>=p0)

def sparse_fit(A,m,n,rng):
    # A complete exact-law CPU simulator of the adaptive circuit from a sparse summary.
    D=1<<m;tau=threshold(n,D);S=D*energy(A)/n**2
    T,c,R=budget(S,tau,D,n);hist={}
    for _ in range(T):
        b,_=sample_prefix(A,m,rng);hist[b]=hist.get(b,0)+1
    ids=sorted(k for k,v in hist.items() if v>=c)
    if not ids:return np.empty(0,int),np.empty(0,complex)
    vals={k:0j for k in ids}
    for j in (0,1):
        for _ in range(R):
            b,t=classical_phase(A,m,ids,j*math.pi/2,rng)
            if b in vals:vals[b]+=(1j**j)*(1-2*t)
    z=np.array(list(vals.values()))*np.sqrt(S*len(ids))/R
    sel=abs(z)>=tau
    return np.array(ids)[sel],z[sel]
