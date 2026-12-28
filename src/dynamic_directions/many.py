"""Shared fit, pilot and address readout."""
from dataclasses import dataclass
import numpy as np
import turns,model
from roots import Grid

def product(p,k):
    v=p.reshape(-1,1<<k)
    return np.outer(v.sum(1),v.sum(0)).ravel()

@dataclass
class Fit:
    g:Grid
    p:np.ndarray
    def query(self,points,q):return model.query(self.g,np.asarray(q),np.asarray(points,float))
    def from_counts(self,counts):
        v=np.zeros_like(self.p)
        for key,value in counts.items():
            i=int(key.replace(' ',''),2) if isinstance(key,str) else int(key)
            if not 0<=i<len(v) or value<0 or int(value)!=value:raise ValueError('bad histogram')
            v[i]+=value
        if v.sum()==0:raise ValueError('empty histogram')
        return v/v.sum()

def fit(X,bits):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<2 or int(bits)!=bits or bits<1:
        raise ValueError('need >=16 unit-cube samples in dimension >=2, positive integral bits')
    g=Grid(X.shape[1],int(bits))
    return Fit(g,turns.source(g,X)[2])
