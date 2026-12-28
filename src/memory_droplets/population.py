"""Quantum memory register and its exact grouped classical evaluator. Angles in radians."""
import numpy as np
from functools import lru_cache
import turns as tr,model
from roots import Grid
from dataclasses import dataclass
def rotation(a):
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def writes(M,a):
    # [label, output, input]. Qubit i lives at little-endian position i.
    v=np.ones((1,1,1))
    for j in range(M):
        v=np.einsum('rij,skl->rsikjl',np.array([np.eye(2),rotation(a)]),v).reshape((2**(j+1),)*3)
    return v
def sweep(M,t,axis):
    assert M>=2 and axis in 'XZ'
    z=np.arange(1<<M);v=np.eye(1<<M)
    for i in range(M):
        j=(i+1)%M
        flip=(1<<i)|((axis=='X')<<j)
        sign=(2*((z>>i)&1)-1)
        if axis=='Z':sign*=1-2*((z>>j)&1)
        v=np.cos(t)*v+np.sin(t)*sign[:,None]*v[z^flip]
    return v
def branches(M,a,t,reverse=False,dephase=False):
    V=writes(M,a)
    A=sweep(M,t,'X');B=sweep(M,t,'Z')
    if reverse:A,B=B,A
    f=V[:,:,0]@A.T
    read=V.transpose(0,2,1)@B
    if dephase:return (read*f[:,None,:]).reshape(1<<M,-1)
    return (read@f[:,:,None])[:,:,0]
@lru_cache(maxsize=512)
def gram(M,a,t,reverse=False,dephase=False):
    J=branches(M,a,t,reverse,dephase)
    K=J@J.T
    assert np.max(np.abs(np.diag(K)-1))<2e-12
    return K
@lru_cache(None)
def distances(M):
    x=np.arange(1<<M);w=np.array([k.bit_count() for k in range(1<<M)])
    return w[x[:,None]^x]
def independent(M,c):return c**distances(M)
def shared(M,c):
    K=np.ones((1<<M,1<<M))
    K[0,1:]=K[1:,0]=c
    return K
def support(g,groups=None):
    idx=np.arange(g.M);r=np.zeros(g.M,dtype=int)
    for j in range(g.d):
        k=j if groups is None else groups[j]
        r|=(((idx>>(j*g.bits))&(g.B-1))!=0).astype(int)<<k
    return r
def unstable(c,V,kappa=1.):
    z=(c*c<=kappa*V)&(V>1e-22);z[0]=False
    return z
def law(F,K):
    v=np.einsum('ij,ij->j',F,K@F)
    assert np.min(v)>-1e-12 and abs(v.sum()-1)<1.e-10
    return np.maximum(0.,v)
def grouped(c,labels,M):
    v=np.zeros((1<<M,len(c)));v[labels,np.arange(len(c))]=c
    return tr.walsh(v)
def explicit(c,labels,M,a,t,reverse=False,dephase=False):
    J=branches(M,a,t,reverse,dephase)
    v=tr.walsh(J[labels].T.copy()*c)
    return np.sum(v*v,axis=0)
def fit_basis(g,X):
    pilot,_,p,jack=tr.source(g,X)
    T=tr.walsh(np.vstack((np.sqrt(p),jack)))
    _,V=tr.diagnostics(T)
    return p,T[0],V
@dataclass
class Memory:
    g:Grid
    p:np.ndarray
    c:np.ndarray
    labels:np.ndarray
    M:int
    a:float
    t:float
    def grouped(self):return grouped(self.c,self.labels,self.M)
    def exact(self,reverse=False,dephase=False):
        return law(self.grouped(),gram(self.M,self.a,self.t,reverse,dephase))
    def circuit(self,reverse=False,dephase=False):
        from memory_gate import compile_memory
        return compile_memory(self.p,self.labels,self.M,self.a,self.t,reverse,dephase)
    def query(self,Q,masses=None):return model.query(self.g,self.exact() if masses is None else masses,np.asarray(Q,float))
    def from_counts(self,counts):
        v=np.zeros(len(self.p))
        for key,value in counts.items():
            idx=int(key.replace(' ',''),2) if isinstance(key,str) else int(key)
            if not 0<=idx<len(v) or int(value)!=value or value<0:raise ValueError('Invalid word or count')
            v[idx]+=value
        if v.sum()==0:raise ValueError('Empty histogram')
        return v/v.sum()
def learn(X,bits,a=None,t=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<16 or X.shape[1]<2 or int(bits)!=bits or bits<1 or not np.all((0<=X)&(X<1)):
        raise ValueError('Supply at least 16 rows in [0,1)^d, d>=2, and positive integral bits per coordinate.')
    if a is None or t is None:
        import settings
        if a is None:a=settings.A
        if t is None:t=settings.T
    g=Grid(X.shape[1],int(bits));p,c,V=fit_basis(g,X)
    return Memory(g,p,c,support(g)*unstable(c,V),g.d,a,t)

def compact(f,K=None):
    """All-cell answer using only the labels that occur among nonzero inputs."""
    if K is None:K=gram(f.M,f.a,f.t)
    ids=np.flatnonzero(f.c!=0.)
    keys,rows=np.unique(f.labels[ids],return_inverse=True)
    F=np.zeros((len(keys),len(f.c)));F[rows,ids]=f.c[ids]
    return law(tr.walsh(F),K[np.ix_(keys,keys)])

def sample(f,rng,shots=1,reverse=False,dephase=False):
    """Exact classical sampler. Small-M implementation with the memory branches tabulated."""
    J=branches(f.M,f.a,f.t,reverse,dephase)
    # Draw auxiliary k, then the discarded memory/environment output y.
    aux=rng.choice(len(f.c),shots,p=f.c*f.c)
    labels=f.labels[aux]
    y=np.empty(shots,int);answer=np.empty(shots,int)
    for r in np.unique(labels):
        ids=np.flatnonzero(labels==r)
        y[ids]=rng.choice(J.shape[1],len(ids),p=J[r]**2)
    # Condition on y, discard k and draw the address. Every y is retained.
    for mode in np.unique(y):
        ids=np.flatnonzero(y==mode)
        weights=tr.walsh(f.c*J[f.labels,mode])**2
        answer[ids]=rng.choice(len(weights),len(ids),p=weights/weights.sum())
    return answer
