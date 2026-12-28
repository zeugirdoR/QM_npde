"""Dimension-growing relative scattering with fitted two-axis controls."""
from functools import lru_cache
from math import sqrt,cos,sin,pi,asin
import numpy as np
from scipy.fft import fftn,ifftn
from roots import validation_loss
from model import gains,transfer

TIMES=(0.,.015625,.03125,.0625,.125,.25,.5,1.,2.,4.,32.)
FACTORS=(0.,.125,.25,.5,1.)

@lru_cache(maxsize=128)
def local(B,t):
    if B<4 or B&(B-1):raise ValueError('B must be a power of two >= 4')
    h=np.fft.ifft(gains(B,t)).real.clip(min=0)
    h=(h+h[(-np.arange(B))%B])/2;h/=h.sum()
    u=np.sqrt(h);v=np.zeros(B)
    # Independent of t. Odd first-neighbor mode is orthogonal to every even root.
    v[1]=1/sqrt(2);v[-1]=-1/sqrt(2)
    return np.stack([u,v],axis=1)

def correlations(X,B):
    # z represents the binned observations. Pair differences use all ordered pairs.
    bins=(B*X).astype(np.int64)
    z=np.exp((2j*pi/B)*np.arange(B))[bins]
    n=len(z)
    a=abs(z.T@z.conj()/n)**2
    b=abs(z.T@z/n)**2
    c=(a-b)/2
    d=np.sqrt(np.maximum(0.,np.diag(c)))
    r=np.divide(c,np.outer(d,d),out=np.zeros_like(c),where=np.outer(d,d)>1.e-12)
    r[abs(r)<1.e-13]=0.;r[abs(1-abs(r))<1.e-12]=np.sign(r[abs(1-abs(r))<1.e-12])
    return np.clip(r,-1,1)

def edges(r,scale):
    return [(i,j,.5*scale*asin(float(r[i,j]))) for i in range(len(r)) for j in range(i+1,len(r)) if scale*r[i,j]!=0]

@lru_cache(maxsize=200)
def indices(d,i,j):
    x=np.arange(1<<d)
    return (2*((x>>i)&1)-1), x^(1<<i)^(1<<j)

def coeff(d,ops,incoherent=False):
    z=np.zeros(1<<d);z[0]=1.
    for i,j,ang in ops:
        sign,ix=indices(d,i,j)
        if incoherent:z=cos(ang)**2*z+sin(ang)**2*z[ix]
        else:z=cos(ang)*z+sin(ang)*sign*z[ix]
    return z

def expand(g,z,t,incoherent=False):
    A=local(g.B,t)
    if incoherent:A=A*A
    u=z.reshape((2,)*g.d)
    for j in range(g.d):u=np.tensordot(u,A.T,axes=(0,0))
    k=u if incoherent else u*u
    assert abs(k.sum()-1)<1.e-10
    return k/k.sum()

def kernel(g,t,ops,incoherent=False):
    return expand(g,coeff(g.d,ops,incoherent),t,incoherent)

def empirical(g,n):
    return fftn(n.reshape((g.B,)*g.d)/n.sum())
def convolve(c,kf):
    y=ifftn(c*kf).real.ravel().clip(min=0)
    return y/y.sum()
def score_heat(g,c,va):
    return min(TIMES,key=lambda t:validation_loss(convolve(c,transfer(g,t)),va))
def estimate(g,X,kind='full',info_only=False):
    tr,va,n=g.split(X);c=empirical(g,tr)
    if kind=='base':
        t=score_heat(g,c,va)
        return convolve(empirical(g,n),transfer(g,t)),dict(t=t)
    if kind=='tuned':
        r=correlations(X[:int(tr.sum())],g.B);best=None
        for gamma in FACTORS:
            op=edges(r,gamma*min(1.,sqrt(g.M/tr.sum())))
            z=coeff(g.d,op)
            for t in TIMES:
                kf=fftn(expand(g,z,t)) if gamma else transfer(g,t)
                score=validation_loss(convolve(c,kf),va)
                if best is None or score<best[0]:best=(score,t,gamma)
        _,t,gamma=best
    else:
        t=score_heat(g,c,va);gamma=1.
    scale=gamma*min(1.,sqrt(g.M/len(X)))
    op=edges(correlations(X,g.B),scale)
    if kind=='reverse':op=op[::-1]
    if info_only:return t,op
    k=kernel(g,t,op,kind=='dephased')
    info=dict(t=t,gamma=gamma,scale=scale,channels=len(op),action=sum(abs(v) for _,_,v in op),
              Z=float(np.prod([abs(cos(v))+abs(sin(v)) for _,_,v in op])))
    return convolve(empirical(g,n),fftn(k)),info
