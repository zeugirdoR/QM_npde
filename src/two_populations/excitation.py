"""Density fit, complete pair graph, exact and approximate classical evaluations."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import ctypes as ct
import numpy as np
import network as nw,turns,pair_scale,model
from roots import Grid

def normalized(x):
    return x/np.linalg.norm(x)
def from_source(g,src):
    bank,plan=nw.from_source(g,src)
    # Binary Fourier and Walsh coincide. Retain one distinct leaf per coordinate.
    X=bank.X if g.bits>1 else np.vstack((bank.X[0],bank.X[1::2]))
    return encode(g,X),bank,plan
def encode(g,X):
    e=normalized(X.sum(0))
    c=X@e;Y=X-c[:,None]*e
    s=np.linalg.norm(Y,axis=1)
    if s[0]>1e-12:
        t=Y[0]/s[0]
    else:
        t=np.eye(1,len(e),int(np.argmin(abs(e))))[0]
    t=normalized(t-e*(t@e))
    s[s<1e-12]=0.
    alpha=np.arctan2(s,c)
    return Fit(g,np.stack((e,t)),alpha)
def fit(X,bits):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<1 or bits<1:raise ValueError('Use >=16 rows with positive d and bits')
    g=Grid(X.shape[1],bits)
    return from_source(g,turns.source(g,X))[0]
@lru_cache(None)
def pairs(N):
    return np.array(list(combinations(range(1,N),2))+[(0,j) for j in range(1,N)],np.int32)
def schedule(alpha,policy):
    mode,A,B=policy;L=len(alpha)-1
    s=np.linalg.norm(np.sin(alpha))/np.sqrt(len(alpha))
    return (A*s/np.sqrt(L) if mode=='scale' else A,B/L)
def edges(alpha,policy):
    a,b=schedule(alpha,policy)
    return [(int(i),int(j),a,b) for i,j in pairs(len(alpha))]
def marginal(state):
    y=state.reshape(-1,2)
    C=y.T@y
    return np.array([2*C[0,1],C[0,0]-C[1,1]])
def terms(basis):
    e,t=basis
    return np.stack([.5*(e*e+t*t),e*t,.5*(e*e-t*t)])
def decode(basis,xz):
    xz=np.asarray(xz)
    return nw.law(np.concatenate((np.ones((*xz.shape[:-1],1)),xz),axis=-1)@terms(basis))
@lru_cache(None)
def kernel():
    f=Path(__file__).resolve().with_name('libpair.so')
    if not f.exists():return None
    op=ct.CDLL(str(f)).propagate
    op.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;op.restype=None
    return op
def exact(alpha,a,b,reverse=False):
    """One output row per angle pair, final state of last row for diagnostics."""
    a,b=[np.ascontiguousarray(np.atleast_1d(t),float) for t in (a,b)]
    assert a.shape==b.shape and a.ndim==1
    N=len(alpha)
    if N<2 or N>24:raise ValueError('Use pair_mps.solve for wide networks. Dense kernel supports 2..24 sites.')
    if np.shape(alpha)!=(N,) or not np.isrealobj(alpha):raise ValueError('Use real initial angles of shape (N,)')
    ij=pairs(N);ij=ij[::-1].copy() if reverse else ij
    v=pair_scale.initial(alpha);out=np.empty((len(a),2));state=np.empty_like(v)
    if kernel() is None:
        for u in range(len(a)):
            state=pair_scale.evolve(alpha,[(i,j,a[u],b[u]) for i,j in ij])
            out[u]=marginal(state)
    else:
        kernel()(N,len(a),len(ij),*[t.ctypes.data for t in [v,ij,a,b,out,state]])
    return out,state
def local(alpha,a,b,dephased=False):
    """Product of marginal approximation, or exact sign-averaged marginals."""
    a,b=np.atleast_1d(a),np.atleast_1d(b)
    x=np.tile(np.sin(2*alpha)[:,None],(1,len(a)));z=np.tile(np.cos(2*alpha)[:,None],(1,len(a)))
    ca=np.cos(a+b);cb=np.cos(a-b);sa=np.sin(a+b);sb=np.sin(a-b)
    U=ca*cb;V=-sa*sb
    for i,j in pairs(len(alpha)):
        if dephased:
            x[i]*=ca;x[j]*=cb
            z[i],z[j]=U*z[i]+V*z[j],V*z[i]+U*z[j]
        else:
            prod=x[i]*x[j]
            x[i],x[j]=ca*x[i]+sa*z[i]*x[j],cb*x[j]+sb*x[i]*z[j]
            z[i],z[j]=U*z[i]+V*z[j]-sa*cb*prod,V*z[i]+U*z[j]-ca*sb*prod
    return np.column_stack([x[0],z[0]])
def single_local(alpha,a,b,dephased=False):
    import math
    x=list(map(math.sin,2*alpha));z=list(map(math.cos,2*alpha))
    ca,cb,sa,sb=math.cos(a+b),math.cos(a-b),math.sin(a+b),math.sin(a-b)
    u,v=ca*cb,-sa*sb
    for i,j in pairs(len(alpha)):
        if dephased:
            x[i]*=ca;x[j]*=cb
            z[i],z[j]=u*z[i]+v*z[j],v*z[i]+u*z[j]
        else:
            prod=x[i]*x[j]
            x[i],x[j]=ca*x[i]+sa*z[i]*x[j],cb*x[j]+sb*x[i]*z[j]
            z[i],z[j]=u*z[i]+v*z[j]-sa*cb*prod,v*z[i]+u*z[j]-ca*sb*prod
    return np.array([x[0],z[0]])
def classical(alpha,w,l):
    # Positive mixture in the same two-dimensional span with data-scaled radius.
    theta=alpha[0]*w
    return np.stack([np.sin(2*theta),np.cos(2*theta)],axis=-1)*np.exp(-2*np.mean(np.sin(alpha)**2)*np.asarray(l))[...,None]
@dataclass
class Fit:
    g:Grid
    basis:np.ndarray
    alpha:np.ndarray
    def law(self,policy,method='coherent'):
        if method=='classical':xz=classical(self.alpha,*policy)
        else:
            a,b=schedule(self.alpha,policy)
            if method=='coherent':xz=exact(self.alpha,a,b)[0][0]
            elif method in ('dephased','product'):xz=single_local(self.alpha,a,b,method=='dephased')
            else:raise ValueError('unknown method')
        return decode(self.basis,xz)
    def query(self,Q,q):return model.query(self.g,q,Q)
    def write(self,path,policy):
        import pair_gate
        return pair_gate.write(path,self.basis,self.alpha,edges(self.alpha,policy))
