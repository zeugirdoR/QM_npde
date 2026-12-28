"""All logical sites measured in X, classical root synthesis from sign moments."""
from pathlib import Path
from functools import cached_property,lru_cache
from dataclasses import dataclass
import numpy as np
import ctypes as ct
import network as nw,excitation as ex,turns,model,pair_scale,read_gate
from roots import Grid
@lru_cache(None)
def kernel():
    f=Path(__file__).resolve().with_name('libread.so')
    if not f.exists():return None
    op=ct.CDLL(str(f)).measure
    op.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;op.restype=None
    return op
@lru_cache(None)
def upper(n):return np.triu_indices(n,1)
@lru_cache(None)
def signs(n):
    if n>18:raise ValueError('Use MPS contractions for wide readout')
    return 1.-2.*((np.arange(1<<n)[:,None]>>np.arange(n))&1)
def join(x,XX=None):
    i,j=upper(x.shape[-1])
    return np.concatenate([x,x[...,i]*x[...,j] if XX is None else XX[...,i,j]],axis=-1)
def unpack(m,n):
    x=m[:n];A=np.eye(n);i,j=upper(n);A[i,j]=A[j,i]=m[n:]
    return x,A
def moments(p):
    z=turns.walsh(p)*np.sqrt(len(p));n=len(p).bit_length()-1
    i,j=upper(n)
    return np.r_[z[1<<np.arange(n)],z[(1<<i)+(1<<j)]]
def dense(alpha,a,b,reverse=False):
    n=len(alpha);a,b=[np.ascontiguousarray(np.atleast_1d(t),float) for t in (a,b)]
    if n<2 or n>20 or np.shape(alpha)!=(n,) or not np.isrealobj(alpha) or len(a)==0 or a.ndim!=1 or b.shape!=a.shape:raise ValueError('Check real inputs, 2..20 sites and one pair of angles per sweep')
    ij=ex.pairs(n);ij=ij[::-1].copy() if reverse else ij
    init=pair_scale.initial(np.asarray(alpha,float));m=np.empty((len(a),n*(n+1)//2));probs=np.empty_like(init)
    if kernel() is None:
        for k in range(len(a)):
            probs=turns.walsh(pair_scale.evolve(alpha,[(i,j,a[k],b[k]) for i,j in ij]))**2
            m[k]=moments(probs)
    else:kernel()(n,len(a),len(ij),*[t.ctypes.data for t in (init,ij,a,b,m,probs)])
    return m,probs
def singles(alpha,a,b,method):
    a,b=np.atleast_1d(a),np.atleast_1d(b)
    x=np.tile(np.sin(2*alpha)[:,None],(1,len(a)));z=np.tile(np.cos(2*alpha)[:,None],(1,len(a)))
    ca,cb,sa,sb=np.cos(a+b),np.cos(a-b),np.sin(a+b),np.sin(a-b)
    u,v=ca*cb,-sa*sb
    if method=='deph':
        n=len(alpha);ni=np.bincount(ex.pairs(n)[:,0],minlength=n)
        return (x*ca**ni[:,None]*cb**(n-1-ni[:,None])).T
    assert method=='prod'
    for i,j in ex.pairs(len(alpha)):
        xy=x[i]*x[j]
        x[i],x[j]=ca*x[i]+sa*z[i]*x[j],cb*x[j]+sb*z[j]*x[i]
        z[i],z[j]=u*z[i]+v*z[j]-sa*cb*xy,v*z[i]+u*z[j]-ca*sb*xy
    return x.T
@dataclass
class Fit:
    g:Grid
    R:np.ndarray
    energy:np.ndarray
    variance:np.ndarray
    @property
    def n(self):return len(self.energy)
    def alpha(self,t):
        # A real product prior whose X means encode signal relative to noise.
        return .5*np.arctan2(np.sqrt(self.energy),np.sqrt(t*self.variance))
    def setting(self,policy):
        t,a,b=policy
        return self.alpha(t),a/(self.n-1),b/(self.n-1)
    def circuit(self,policy):
        alpha,a,b=self.setting(policy)
        return alpha,[(int(i),int(j),a,b) for i,j in ex.pairs(self.n)]
    @cached_property
    def map(self):
        i,j=upper(self.n+1)
        return 2*self.R[i]*self.R[j]
    @cached_property
    def offset(self):return (self.R**2).sum(0)
    def via_map(self,m):
        return nw.law(self.offset+m@self.map)
    def decode(self,m):
        x,A=unpack(m,self.n)
        C=np.eye(self.n+1);C[0,1:]=C[1:,0]=x;C[1:,1:]=A
        return nw.law(np.einsum('ij,ij->j',self.R,C@self.R))
    def independent(self,x):
        return nw.law((self.R[0]+x@self.R[1:])**2+(1-x*x)@(self.R[1:]**2))
    def law(self,policy,method='net'):
        alpha,a,b=self.setting(policy)
        if method=='net':return self.decode(dense(alpha,a,b)[0][0])
        return self.independent(singles(alpha,a,b,method)[0])
    def measure(self,counts):
        p=counts/np.sum(counts)
        if len(p)!=1<<self.n:raise ValueError('Use index sum_i bit_i 2^i')
        return self.decode(moments(p))
    def query(self,Q,q):return model.query(self.g,q,Q)
    def write(self,path,policy):
        return read_gate.write(path,*self.circuit(policy))
def encode(g,src,wide=False):
    x=np.sqrt(src[2]);N=g.m*(g.m+1)//2 if wide else g.d*min(g.bits,2)
    if N<2 or N>=g.M:raise ValueError('Require 2 <= logical sites < cells')
    root=turns.walsh(x);E,V=turns.diagnostics(turns.walsh(np.vstack([x,src[3]])))
    use=(V>1.e-22)&(E<=V)&(E>1.e-26);use[0]=False
    idx=np.flatnonzero(use)
    idx=idx[np.argsort(E[idx]/V[idx],kind='stable')]
    # Equal-count blocks from most uncertain to most reliable. Empty modes carry no weight.
    T=np.zeros((N+1,g.M));T[0,~use]=root[~use]
    energy=np.zeros(N);variance=np.zeros(N)
    for k,p in enumerate(np.array_split(idx,N)):
        T[k+1,p]=root[p];energy[k]=E[p].sum();variance[k]=V[p].sum()
    return Fit(g,turns.walsh(T),energy,variance)
def fit(X,bits,wide=False):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<2 or bits<1:raise ValueError('Use >=16 rows with at least two variables and positive bits')
    g=Grid(X.shape[1],bits)
    return encode(g,turns.source(g,X),wide)
