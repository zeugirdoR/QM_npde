"""Three-copy swap Droplets. Analytical laws and an optional OpenQASM implementation."""
from dataclasses import dataclass
import numpy as np
import turns,model,swap_gate
from roots import Grid

def normalize(v):
    x=np.asarray(v,float).ravel()
    if not np.all(np.isfinite(x)) or x.min() < -1e-12 or abs(x.sum()-1)>1e-9:
        raise ArithmeticError('Invalid law')
    x=np.maximum(x,0.)
    return x/x.sum()

def coeff(u,sign=1,record='none'):
    """u = sin(t)^2. Return product-mixture and signed interference coefficients."""
    if not (0<=u<=1) or sign not in (-1,1): raise ValueError('bad setting')
    if record=='none':return u**4,2*sign*(1-u)*u*u*(1-3*u)
    if record=='block':return u**4,0.
    if record=='all':return (u-.5*u*u)**2,0.
    raise ValueError('unknown record type')

def components(p,k):
    X=np.sqrt(p.reshape(-1,1<<k).T)
    G=X@X.T
    mu=np.sum(G*G)
    D=G@X-mu*X
    p0=p.reshape(-1,1<<k)
    return (np.outer(p0.sum(1),p0.sum(0)).ravel()-p,
            (X*D).T.ravel(),D.T.ravel(),float(mu))

def product(p,k):
    v=p.reshape(-1,1<<k)
    return np.outer(v.sum(1),v.sum(0)).ravel()

def exact(p,k,u,sign=1,record='none'):
    b,c=coeff(u,sign,record)
    if c==0:return normalize((1-b)*p+b*product(p,k))
    D,F,_,_=components(p,k)
    return normalize(p+b*D+c*F)

def tangent(p,k,eta):
    s=np.sqrt(p)+eta*components(p,k)[2]
    return s*s/(s@s)

@dataclass
class Fit:
    g:Grid
    p:np.ndarray
    @property
    def k(self):return self.g.bits*(self.g.d//2)
    def law(self,u,sign=1,record='none'):return exact(self.p,self.k,u,sign,record)
    def program(self,u,sign=1,record='none'):
        coeff(u,sign,record)
        return swap_gate.compile_qasm(self.p,self.k,np.arcsin(np.sqrt(u)),sign,record)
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
