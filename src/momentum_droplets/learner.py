"""Sector-specific scattering via alternating projection on two sets of row norms."""
from functools import lru_cache
from math import sqrt,log
import numpy as np
from scipy.fft import fftn,ifftn

@lru_cache(maxsize=256)
def order(g):
    k=np.arange(g.M);o=np.zeros(g.M,np.int16)
    for _ in range(g.d):
        o+=(k%g.B!=0);k//=g.B
    return o
def fourier(g,n,max_order=None,cut=1.):
    f=fftn(n.reshape((g.B,)*g.d)/n.sum())
    keep=abs(f.ravel())>=cut*sqrt(log(g.M)/n.sum())
    keep[0]=True
    if max_order is not None:keep &= order(g)<=max_order
    tmp=ifftn((keep*f.ravel()).reshape(f.shape)).real.ravel()
    p=tmp.clip(min=0.)
    return p/p.sum(),f.ravel(),keep
def transform(g,y,inverse=False):
    shp=(g.B,)*g.d+y.shape[1:]
    call=ifftn if inverse else fftn
    return call(y.reshape(shp),axes=tuple(range(g.d)),norm='ortho').reshape(y.shape)
def project(a,r):
    v=np.sqrt(np.sum(a.real*a.real+a.imag*a.imag,axis=1))
    z=a*(r/np.where(v==0.,1.,v))[:,None]
    sel=v==0.
    if sel.any():z[sel,0]=r[sel]
    return z
@lru_cache(maxsize=120)
def seed_tags(M,rank):
    # Fixed, data-independent phase diversity. Signal frequencies share the first tag.
    if rank==1:return np.ones((M,1),complex)
    rng=np.random.default_rng(42691+M*17+rank)
    z=np.zeros((M,rank),complex)
    z[:,1:]=np.exp(2j*np.pi*rng.random((M,rank-1)))/sqrt(rank-1)
    return z

def mass(y):
    q=np.sum(y.real*y.real+y.imag*y.imag,axis=1)
    assert abs(q.sum()-1)<2.e-10
    return q/q.sum()
def fit(g,n,max_order=None,rank=4,iters=8,detail=False,cut=1.,pilot=None):
    target,mom,mask=fourier(g,n,max_order,cut)
    if pilot is not None:target=pilot
    c=transform(g,np.sqrt(n/n.sum()))
    a=abs(c);b=np.sqrt(target)
    tags=seed_tags(g.M,rank).copy()
    tags[mask]=0;tags[mask,0]=1
    Z=c[:,None]*tags
    hist=[]
    for j in range(iters+1):
        y=transform(g,Z,True)
        if detail or j==iters:
            q=mass(y)
            hist.append(float(np.linalg.norm(np.sqrt(q)-b)/sqrt(2)))
        if j<iters:
            z=transform(g,project(y,b))
            Z=project(z,a)
    if detail:
        assert np.max(abs(np.linalg.norm(Z,axis=1)-a))<2.e-11
        assert max(np.diff(hist),default=0.)<2.e-10
        nonzero=a>0
        tags[nonzero]=Z[nonzero]/c[nonzero,None]
        return q,dict(target=target,mom=mom,keep=mask,c=c,Z=Z,tags=tags,history=hist)
    return q,dict(gap=hist[-1],kept=int(mask.sum()))
def collapse(g,n):
    # Full inputs with identical outgoing displacement state in every total-momentum block.
    p=n/n.sum();return p
def heavy(g,n,result):
    return int(np.sum(result['keep'] & (order(g)>=3)))
