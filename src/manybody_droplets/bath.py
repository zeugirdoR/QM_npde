"""Exact marginal of a coherent collision detector. No tomography or accepted flag."""
from functools import lru_cache
from math import log,sqrt
import numpy as np
from scipy.special import gammainc
from scipy.fft import dctn,idctn,fftn,ifftn
from roots import fwht,validation_loss
ALPHA=.01
R=4
BASES=('fourier','cosine','walsh','haar')
CUTOFFS=(1.50,1.10,.85,.62)
BLIND=(0.,.125,.25,.375,.5,.625,.75,.875,.95)

@lru_cache(None)
def haar(B):
    # Orthonormal 1D Haar rows, coarse to fine, with DC first.
    rows=[np.ones(B)/sqrt(B)]
    b=B
    while b>=2:
        for start in range(0,B,b):
            row=np.zeros(B);row[start:start+b//2]=1/sqrt(b);row[start+b//2:start+b]=-1/sqrt(b)
            rows.append(row)
        b//=2
    return np.array(rows)

def separable(g,mat,x):
    y=x.reshape((g.B,)*g.d)
    for _ in range(g.d):
        y=(y.reshape(-1,g.B)@mat.T).T.reshape(y.shape)
    return y.ravel()

def F(g,basis,x,inv=False):
    # The FFT modes are complex. Never discard the imaginary component in readout.
    if basis=='walsh':return fwht(x)/sqrt(g.M)
    if basis=='haar':return separable(g,haar(g.B).T if inv else haar(g.B),x)
    if basis=='fourier':method=ifftn if inv else fftn
    elif basis=='cosine':method=idctn if inv else dctn
    else:raise ValueError(basis)
    return method(x.reshape((g.B,)*g.d),norm='ortho').ravel()

@lru_cache(None)
def spread(B,basis):
    if basis=='haar':return haar(B).T**2
    if basis=='cosine':return idctn(np.eye(B),axes=(0,),norm='ortho')**2
    raise ValueError(basis)

def diagonal(g,basis,d):
    if basis in ('fourier','walsh'):return d.sum()/g.M
    return separable(g,spread(g.B,basis),d)

def pilot(n):
    return np.sqrt((n+ALPHA)/(n.sum()+ALPHA*len(n)))

def exposure(g,N,cut,r=R):
    return (4*r/(cut*cut*log(g.M)))*(N+ALPHA*g.M)

def survival(p,L,r=R):
    # P[Poisson(L p_k) >= r]. Uniform mode never tagged.
    s=gammainc(r,L*p)
    s[0]=1.
    return s

def law(g,basis,c,s,mode='tag'):
    p=abs(c)**2
    a=abs(F(g,basis,c*s,True))**2
    if mode=='tag':
        # Every label is retained, including the probability in tagged modes.
        q=a+diagonal(g,basis,p*(1-s*s))
    elif mode=='flag':
        # A single record of pass/fail without a distinct weak label.
        q=a+abs(F(g,basis,c*(1-s),True))**2+diagonal(g,basis,2*p*s*(1-s))
    else:raise ValueError(mode)
    return q/q.sum()

def purity(c,s):
    a=abs(c*s)**2;d=(1-s*s)*abs(c)**2
    return float(a.sum()**2+2*np.dot(a,d)+np.dot(d,d))

def path(g,n,mode='tag',r=R):
    x=pilot(n);N=int(n.sum())
    yield ('none',0.),x*x
    for basis in BASES:
        c=F(g,basis,x)
        p=abs(c)**2
        for a in (BLIND if mode=='blind' else CUTOFFS):
            if mode=='blind':
                s=np.full(len(p),a);s[0]=1.
            else:s=survival(p,exposure(g,N,a,r),r)
            yield (basis,a),law(g,basis,c,s,'flag' if mode=='flag' else 'tag')

def predict(g,n,key,mode='tag',r=R,meta=False):
    x=pilot(n);basis,a=key;N=int(n.sum())
    if basis=='none':
        return (x*x,dict(L=0.,purity=1.,tagmass=0.)) if meta else x*x
    c=F(g,basis,x)
    if mode=='blind':s=np.full(len(x),a);s[0]=1.;L=0.
    else:L=exposure(g,N,a,r);s=survival(abs(c)**2,L,r)
    q=law(g,basis,c,s,'flag' if mode=='flag' else 'tag')
    if not meta:return q
    return q,dict(L=L,purity=purity(c,s),tagmass=float((1-s)@(abs(c)**2)))

def choose(g,tr,v,mode='tag',r=R):
    return min(path(g,tr,mode,r),key=lambda pair:validation_loss(pair[1],v))[0]

def fit(g,X,mode='tag',r=R,meta=False):
    tr,v,n=g.split(X)
    key=choose(g,tr,v,mode,r)
    if not meta:return predict(g,n,key,mode,r)
    q,info=predict(g,n,key,mode,r,True)
    return q,dict(rule=key,**info)

def simulate(g,X,S,rng):
    # Exact ideal shot law with independent Poisson replica tuples per shot.
    # No draws are rejected. No calculation of the unknown continuous truth.
    tr,v,n=g.split(X)
    episodes=[]
    def acquire(q,N,key):
        L=0. if key[0]=='none' else exposure(g,N,key[1])
        counts=rng.multinomial(S,q/q.sum())
        assert counts.sum()==S
        episodes.append(L)
        return counts
    best=np.inf;choice=None
    for key,q in path(g,tr):
        obs=acquire(q,tr.sum(),key)
        crit=validation_loss((obs+.5)/(S+g.M*.5),v)
        if crit<best:choice=key;best=crit
    q=predict(g,n,choice)
    hist=acquire(q,n.sum(),choice)
    return hist/S,choice,episodes,q
