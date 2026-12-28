"""Common grid, ordinary count transform and classical baseline helpers."""
from dataclasses import dataclass
import numpy as np
from math import sqrt, cos, sin, atan2, pi
from scipy.special import gammaln

@dataclass(frozen=True)
class Grid:
    d:int
    bits:int
    @property
    def m(self):return self.d*self.bits
    @property
    def B(self):return 1<<self.bits
    @property
    def M(self):return 1<<self.m
    def labels(self,X):
        if X.ndim!=2 or X.shape[1]!=self.d or not np.all((0<=X)&(X<1)):
            raise ValueError('Use finite rows in [0,1)^d')
        return (self.B*X).astype(np.int64) @ (1<<(self.bits*np.arange(self.d)))
    def counts(self,X):return np.bincount(self.labels(X),minlength=self.M)
    def split(self,X):
        ids=self.labels(X)
        k=3*len(ids)//4
        a=np.bincount(ids[:k],minlength=self.M)
        b=np.bincount(ids[k:],minlength=self.M)
        return a,b,a+b

def fwht(x):
    """Unnormalized Walsh transform on a vector of length a power of two."""
    w=x.copy()
    step=1
    while step<len(x):
        u=w.reshape(-1,2*step)
        v=u[:,:step].copy()
        u[:,:step]+=u[:,step:]
        u[:,step:]=v-u[:,step:]
        step*=2
    return w

def target(counts,alpha=.5):
    # Posterior mean of sqrt(cell mass), normalized to unit Euclidean norm.
    a=counts+alpha
    t=np.exp(gammaln(a+.5)-gammaln(a))
    return t/np.linalg.norm(t)

def validation_loss(p,v):
    # A tiny uniform floor is used only to compare models on the validation rows.
    return -np.log(.999*p+.001/p.size)@v/v.sum()

