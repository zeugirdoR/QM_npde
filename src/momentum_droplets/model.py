"""Classical heat baseline on the empirical joint root, as in the preceding experiment."""
import numpy as np
from scipy.fft import fftn,ifftn
from functools import lru_cache
from roots import validation_loss
def gains(B,t):
    j=np.arange(B);return np.exp(-4*t*np.sin(np.pi*j/B)**2)
@lru_cache(maxsize=256)
def transfer(g,t):
    a=gains(g.B,t)
    return tensor(a,g.d)
def tensor(a,d):
    v=a.copy()
    for i in range(1,d):v=v[...,None]*a
    return v
def normp(x):
    y=x.ravel().clip(min=0);return y/y.sum()
def filtered(g,b,t):
    v=ifftn(fftn(b.reshape((g.B,)*g.d))*transfer(g,t)).real.ravel()
    p=min(1.,float(v@v))
    return normp(v*v),p

def choose(g,X,mode='root'):
    train,val,alln=g.split(X)
    def score(n,t):
        src=n.reshape((g.B,)*g.d)/n.sum()
        if mode=='root':return filtered(g,np.sqrt(src),t)[0]
        return normp(ifftn(fftn(src)*transfer(g,t)).real)
    candidates=[0.,.015625,.03125,.0625,.125,.25,.5,1.,2.,4.,32.]
    best=min(candidates,key=lambda t:validation_loss(score(train,t),val))
    return score(alln,best),best
