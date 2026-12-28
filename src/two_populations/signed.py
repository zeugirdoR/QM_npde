"""Signed pair rotations from independent estimates of self-dual ignorance."""
import numpy as np, ctypes as ct
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import pairamp as pa,turns,model,study,trials,truth
from roots import Grid
from network import law
@lru_cache(None)
def library():
    path=Path(__file__).resolve().with_name('libsigned.so')
    f=ct.CDLL(str(path)).simulate
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_double,ct.c_int,ct.c_void_p];f.restype=None
    return f
def circuit(n,a):
    return [(int(i),int(j),float(v)) for (i,j),v in zip(pa.rd.ex.pairs(n),a[pa.order(n)])]
def dense(n,a,x,deph=False):
    if not 2<=n<=20 or abs(x)>1:raise ValueError('Use 2..20 qubits and |x|<=1 for dense simulation')
    ij=pa.rd.ex.pairs(n);a=np.atleast_2d(a)
    if a.ndim!=2 or a.shape[1]!=len(ij) or not np.all(np.isfinite(a)):raise ValueError('Invalid angles')
    a=np.ascontiguousarray(a[:,pa.order(n)],float)
    p=np.empty((len(a),1<<n))
    library()(n,len(a),len(ij),ij.ctypes.data,a.ctypes.data,x,int(deph),p.ctypes.data)
    return law(p)
def rotate_mps(A,x):
    alpha=.5*np.arcsin(x);c=np.cos(alpha);s=np.sin(alpha)
    return [np.stack([c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]],axis=1) for v in A]
def mps(n,a,x,chi):
    import all_mps,fourmps
    A,d=all_mps.propagate(np.zeros(n),[(i,j,u,u) for i,j,u in circuit(n,a)],chi)
    return fourmps.read(rotate_mps(A,x)),d
def geometry(f,x):
    """Null law and exact density derivatives. Edge rows in lexicographic order."""
    n=f.n;i,j=pa.pairs(n);z2=1.-x*x
    r=f.R[0];u=f.R[1:n+1];P=f.R[n+1:];m=len(r);D=np.empty_like(P)
    q0=np.empty_like(r)
    # Use a chunk for wide graphs to avoid an extra n x n x D allocation.
    for start in range(0,m, min(4096,max(16,1200000//(n*n)))):
        sl=slice(start,min(start+min(4096,max(16,1200000//(n*n))),m))
        W=np.zeros((len(r[sl]),n,n));W[:,i,j]=W[:,j,i]=P[:,sl].T
        b=u[:,sl]+x*W.sum(2).T
        mu=r[sl]+x*u[:,sl].sum(0)+x*x*P[:,sl].sum(0)
        q0[sl]=mu*mu+z2*(b*b).sum(0)+z2*z2*(P[:,sl]**2).sum(0)
        # Average the sign polynomial over all sites except endpoints i and j.
        h=P[:,sl];v=b[i];w=b[j]
        D[:,sl]=4*z2*((mu-x*(v+w)+x*x*h)*h+(v-x*h)*(w-x*h)+z2*(W@W)[:,i,j].T)
    return law(q0),D
def scores(q,D,emp,smoothed):
    r=np.sqrt(q);V=np.divide(D,r,out=np.zeros_like(D),where=r>0)
    J=np.einsum('ij,ij->i',V,V)
    target=np.stack((2*(np.sqrt(emp)-r),2*(np.sqrt(smoothed)-r),
        np.divide(emp-q,r,out=np.zeros_like(r),where=r>0)))
    return J,target@V.T
def rotation(n,J,G,m,params):
    """params=(score type, ridge, scale) or a bank thereof."""
    k,r,t=np.atleast_2d(np.array(params,float)).T
    v=G[k.astype(int)]/(J[None]+r[:,None]/m)
    bound=1./np.sqrt(n-1)
    return np.clip(v,-bound,bound)*t[:,None]
def classical(q,D,a):
    # Retraction of the same first-order tangent onto the normalized root sphere.
    r=np.sqrt(q)
    v=np.divide(a@D,2*r,out=np.zeros(a.shape[:-1]+r.shape),where=r>0)
    p=(r+v)**2
    return p/p.sum(-1,keepdims=True)
@dataclass
class Split:
    f:pa.Fit
    emp:np.ndarray
    smooth:np.ndarray
    m:int
    def geom(self,x):
        q,D=geometry(self.f,x)
        return q,D,*scores(q,D,self.emp,self.smooth)
    def params(self,policy):
        x=policy[0];q,D,J,G=self.geom(x)
        return q,D,rotation(self.f.n,J,G,self.m,policy[1:])[0]
    def law(self,policy,method='net'):
        x=policy[0];q,D,a=self.params(policy);n=self.f.n
        if method=='zero':return q
        if method=='class':return classical(q,D,a)
        if method=='tangent':
            from s_tangent import gram
            return self.f.decode(gram(n,a,x))
        if method not in ('net','deph'):raise ValueError(method)
        return self.f.from_prob(dense(n,a,x,method=='deph')[0])
def split(g,X,n=None,folds=2):
    chunks=np.array_split(X,folds);src=[turns.source(g,c) for c in chunks]
    fits=[]
    for k,C in enumerate(chunks):
        train=src[1-k] if folds==2 else turns.source(g,np.concatenate(chunks[:k]+chunks[k+1:]))
        fits.append(Split(pa.encode(g,train,n),g.counts(C)/len(C),src[k][2],len(C)))
    return fits
def data(r,n=None,folds=2):
    name=r['case'];_,d,b=next(y for y in trials.CASES if y[0]==name)
    g=Grid(d,b);X,W=trials.sample(name,g,r['n'],r['seed'])
    return g,X,W,split(g,X,n,folds)
def fit(X,bits,policy=None,method='net'):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if policy is None:policy=study.read('s_policy.json')['0'][{'class':'root','zero':'zero'}.get(method,method)]
    return g,np.mean([b.law(policy,method) for b in split(g,X)],axis=0)
