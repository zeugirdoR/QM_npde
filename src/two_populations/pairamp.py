"""Orthogonal root components for empty, single and pair sign characters."""
from dataclasses import dataclass
from functools import cached_property,lru_cache
from itertools import combinations
from pathlib import Path
import ctypes as ct
import numpy as np
import turns,model,readable as rd, pair_scale,read_gate
from roots import Grid
from network import law
@lru_cache(None)
def kernel():
    path=Path(__file__).resolve().with_name('libamp.so')
    if not path.exists():return None
    f=ct.CDLL(str(path)).pulse
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;f.restype=None
    return f
@lru_cache(None)
def pairs(n):
    return np.array(list(combinations(range(n),2)),dtype=int).T
@lru_cache(None)
def order(n):
    loc={tuple(e):i for i,e in enumerate(pairs(n).T)}
    return np.array([loc[tuple(e)] for e in rd.ex.pairs(n)])
@lru_cache(None)
def labels(n):
    return [()]+[(i,) for i in range(n)]+list(combinations(range(n),2))
@lru_cache(None)
def xor(n):
    if n>20:raise ValueError('Use tensor contractions at large width')
    masks=np.array([sum(1<<i for i in a) for a in labels(n)])
    return masks[:,None]^masks
@lru_cache(None)
def compact(n):
    mat=xor(n);i,j=np.triu_indices(len(mat),1)
    mask,pos=np.unique(mat[i,j],return_inverse=True)
    return i,j,mask.ravel(),pos.ravel()
def moments(p):
    return turns.walsh(p)*np.sqrt(p.shape[-1])
def law_signs(x):
    y=np.ones(x.shape[:-1]+(1,))
    for t in np.moveaxis(x,-1,0):
        y=np.concatenate([y*(.5+.5*t[...,None]),y*(.5-.5*t[...,None])],axis=-1)
    return law(y)
def full(alpha,a,b):
    n=len(alpha)
    if not 2<=n<=20:raise ValueError('Dense test limited to 2 to 20 sites')
    ij=rd.ex.pairs(n)
    a,b=(np.ascontiguousarray(np.atleast_2d(t),dtype=float) for t in (a,b))
    if a.shape!=b.shape or a.shape[1]!=len(ij):raise ValueError('Bad edge array')
    v=pair_scale.initial(alpha);p=np.empty((len(a),len(v)))
    if kernel() is None:
        for k in range(len(a)):
            p[k]=turns.walsh(pair_scale.evolve(alpha,[(i,j,u,w) for (i,j),u,w in zip(ij,a[k],b[k])]))**2
    else:kernel()(n,len(a),len(ij),*[y.ctypes.data for y in (v,ij,a,b,p)])
    return law(p)
def local(alpha,a,b,method):
    x=np.tile(np.sin(2*alpha),(len(a),1));z=np.tile(np.cos(2*alpha),(len(a),1))
    if method not in ('prod','deph'):raise ValueError(method)
    for k,(i,j) in enumerate(rd.ex.pairs(len(alpha))):
        u,v=a[:,k]+b[:,k],a[:,k]-b[:,k];c,d=np.cos(u),np.cos(v)
        if method=='deph':x[:,i]*=c;x[:,j]*=d
        else:
            s,t=np.sin(u),np.sin(v);xy=x[:,i]*x[:,j]
            x[:,i],x[:,j]=c*x[:,i]+s*z[:,i]*x[:,j],d*x[:,j]+t*z[:,j]*x[:,i]
            z[:,i],z[:,j]=c*d*z[:,i]-s*t*z[:,j]-s*d*xy,c*d*z[:,j]-s*t*z[:,i]-c*t*xy
    return np.clip(x,-1.,1.)
@dataclass
class Fit:
    g:Grid
    n:int
    R:np.ndarray
    E:np.ndarray
    V:np.ndarray
    @cached_property
    def h(self):return np.divide(self.E,self.V,out=np.zeros_like(self.E),where=self.V>0)
    def setting(self,t,abc):
        # t < 0 is the vacuum control. Include half of incident edge energies in each site's drive.
        i,j=pairs(self.n)
        def pooled(v):
            w=.5*v[self.n:]
            return v[:self.n]+np.bincount(i,w,minlength=self.n)+np.bincount(j,w,minlength=self.n)
        alpha=np.zeros(self.n) if t<0 else .5*np.arctan2(np.sqrt(pooled(self.E)),np.sqrt(t*pooled(self.V)))
        A,C,L=np.atleast_2d(abc).T[:,:,None]
        h=self.h[self.n:][order(self.n)]
        a=(A+L*(h-.5))/(self.n-1)
        return alpha,a,np.broadcast_to(C/(self.n-1),a.shape)
    def circuit(self,policy):
        alpha,a,b=self.setting(policy[0],policy[1:])
        return alpha,[(int(i),int(j),u,w) for (i,j),u,w in zip(rd.ex.pairs(self.n),a[0],b[0])]
    def write(self,path,policy):return read_gate.write(path,*self.circuit(policy))
    def decode(self,G):
        return law(np.einsum('ij,ij->j',self.R,G@self.R))
    def from_prob(self,p):
        return self.decode(moments(p)[xor(self.n)])
    def diag(self,m):
        m=np.clip(m,-1.,1.);r=self.R[1:]
        return law((self.R[0]+m@r)**2+(1-m*m)@(r*r))
    def independent(self,x):
        n=self.n;i,j=pairs(n)
        v=1.-x*x;u=self.R[1:n+1];W=self.R[n+1:]
        mu=self.R[0]+x@u+(x[i]*x[j])@W
        # Orthogonal expansion in centered, independent signs.
        z=u.copy()
        for k in range(n):
            h=(i==k)|(j==k)
            z[k]+=x[i[h]+j[h]-k]@W[h]
        return law(mu**2+v@(z*z)+(v[i]*v[j])@(W*W))
    def law(self,policy,method='net'):
        args=self.setting(policy[0],policy[1:])
        if method=='net':return self.from_prob(full(*args)[0])
        return self.independent(local(*args,method)[0])
    @cached_property
    def map(self):
        i,j,masks,pos=compact(self.n)
        T=np.zeros((len(masks),self.g.M))
        for k,l,h in zip(i,j,pos):T[h]+=2*self.R[k]*self.R[l]
        return T
    @cached_property
    def offset(self):return (self.R*self.R).sum(0)
    def batch(self,p):
        return law(self.offset+moments(p)[:,compact(self.n)[2]]@self.map)
    def query(self,X,q):return model.query(self.g,q,X)
def encode(g,src,n=None):
    n=g.d*min(g.bits,2) if n is None else n
    if not 2<=n<g.M:raise ValueError('Need at least two qubits and more cells than sites')
    root=np.sqrt(src[2]);y=turns.walsh(np.vstack([root,src[3]]));u=y[0];E,V=turns.diagnostics(y)
    mask=(V>1.e-22)&(E>1.e-26)&(E<=V);mask[0]=False
    idx=np.flatnonzero(mask);idx=idx[np.argsort(E[idx]/V[idx],kind='stable')]
    labs=labels(n);ids=sorted(range(1,len(labs)),key=lambda k:sum(labs[k])/len(labs[k]))
    T=np.zeros((len(labs),g.M));T[0,~mask]=u[~mask]
    e=np.zeros(len(ids));v=np.zeros(len(ids))
    for k,z in zip(ids,np.array_split(idx,len(ids))):
        T[k,z]=u[z];e[k-1]=E[z].sum();v[k-1]=V[z].sum()
    return Fit(g,n,turns.walsh(T),e,v)
def fit(X,bits,n=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<2 or bits<1 or not (np.all(X>=0) and np.all(X<1)):raise ValueError('Need finite rows in the unit cube and positive bits')
    g=Grid(X.shape[1],bits)
    return encode(g,turns.source(g,X),n)
