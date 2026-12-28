"""Coherently overlapping readout. No measurements or conditional state selection in the circuit."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
import memory as hm, hm_graph, dynamic as dy, turns, twopop as tp, signed as sg, study
from roots import Grid
P=(1.55,.35,1.2,-.075,1.7)
@lru_cache(None)
def library():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libop.so'))).coeff
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;f.restype=None
    return f
def L(x,transpose=False):
    x=x.copy();m=x.shape[-1].bit_length()-1
    for i in (reversed(range(m)) if transpose else range(m)):
        q=x.reshape(-1,2<<(i));h=1<<i
        # skip p=0 pair for EACH independent vector
        c=np.sqrt(.5);s=-c if transpose else c
        skip=q[::1<<(m-1-i),[0,h]].copy()
        a=q[:,:h];b=q[:,h:]
        a[:],b[:]=c*a-s*b,s*a+c*b
        q[::1<<(m-1-i),[0,h]]=skip
    return x
def rotate(v,theta):
    y=v.copy();c,s=np.cos(theta),np.sin(theta)
    y[...,2::2]=c*v[...,2::2]-s*L(v[...,1::2],True)[...,1:]
    y[...,3::2]=c*v[...,3::2]+s*L(v[...,::2])[...,1:]
    return y
def coeff(X,Z,u,pinch=False):
    D=len(X.r);out=np.zeros((6,D))
    if pinch:Z=np.zeros(1);u=np.array([np.linalg.norm(u)])
    args=[Z,u,X.w,X.c,X.sn,out]
    assert all(v.dtype==np.float64 and v.flags.c_contiguous for v in args)
    assert pinch or (Z.shape==(D,len(u)) and u.ndim==1)
    library()(D,D if pinch else len(u),int(pinch),*[v.ctypes.data for v in args])
    return out
def evaluate(poly,theta,twirl=False):
    c,s=np.cos(theta),np.sin(theta)
    zero=0.*s
    return tp.normalize(np.stack([zero+1.,c*c,s*s,c,zero if twirl else s,zero if twirl else c*s],axis=-1)@poly)
def chain(m,g,e,j):
    """Column of the forward return chain in the intermediate history basis."""
    x=np.zeros(1<<m);x[0]=1
    for i in range(m):
        h=1<<i;t=(j>>i)&1
        for z in range(2 if i else 1):
            sl=slice(z*h//2,(z+1)*h//2 if i else 1);out=slice(sl.start+h,sl.stop+h)
            a=g+e*z;c=np.cos(a);s=np.sin(a)
            x[out]=x[sl]*(c if t else s);x[sl]*=(-s if t else c)
    return x
def column(xi,g,e,j):
    D=len(xi);m=D.bit_length()-1
    a=turns.walsh(xi*chain(m,g,e,j))*np.sqrt(D)
    for i in range(m):
        if (j>>i)&1:a.reshape(-1,2<<i)[:,1<<i:]*=-1
    return a
@lru_cache(8)
def kernel(m,angles):
    return hm.compiled(m,*angles).Z
@lru_cache(8)
def dephased(m,angles):
    """Exact history pinch via the distribution of the XOR of history and return."""
    b,d,g,e=angles;D=1<<m
    # Sum a two-state chain for each difference mask. State records previous intermediate bit.
    i=np.arange(D);mx=np.zeros((2,D));mx[0]=1.;diag=np.ones(D)
    for j in range(m):
        q=np.empty_like(mx);diff=(i>>j)&1
        for t in (0,1):
            birth=np.sin if t else np.cos
            q[t]=sum(mx[p]*birth(b+d*p)**2*np.where(diff,np.sin(g+e*p)**2,np.cos(g+e*p)**2) for p in (0,1))
        mx=q;diag*=np.cos(g+e*((i>>(j-1))&1)) if j else np.cos(g)
    mu=mx.sum(0)
    diag*=dy.paths(m,b,d,m)[0]
    # Walsh outcome indexed by XOR. Its zero component carries all reference overlap.
    W=np.ones((D,D))
    for j in range(m):
        sl=W.reshape(D//(2<<j),2,1<<j,D//(2<<j),2,1<<j)
        sl[:,1,:,:,1,:]*=-1
    W*=np.sqrt(mu)
    return W,diag,mu
def poly(X,kind='net',angles=P[1:]):
    m=X.m;u=hm_graph.phase(m)*X.a
    if kind=='pinch':return coeff(X,None,u,True)
    if kind=='history':
        Z,diag,mu=dephased(m,tuple(angles))
        v=np.zeros_like(u);v[0]=diag@X.a/np.sqrt(mu[0]) if mu[0]>0 else 0.
        y=coeff(X,Z,v);y[0]+=(u@u-v@v)*X.r**2;return y
    return coeff(X,kernel(m,tuple(angles)),u)
class Sampler:
    """Exact column-first classical simulation of the unconditional A marginal."""
    def __init__(self,X,theta,angles=P[1:]):
        self.X=X;self.theta=theta;self.angles=tuple(angles);self.u=hm_graph.phase(X.m)*X.a
        self.xi=hm.emitted(X.m,*angles[:2])
        self.weights=X.w**2;self.weights[0]=self.u@self.u
        self.weights/=self.weights.sum()
    def conditional(self,j):
        v=self.X.w*column(self.xi,*self.angles[2:],j)
        v[0]=self.u[j]
        return self.X.inverse(rotate(v,self.theta))**2
    def draw(self,rng):
        D=len(self.u);k=rng.choice(D,p=self.weights)
        z=hm.row(self.X.m,k,self.xi,*self.angles[2:]) if k else self.u
        j=rng.choice(D,p=z*z/(z@z))
        y=self.conditional(j)
        return rng.choice(D,p=y/y.sum())
def fit(X,bits,kind='net',theta=None,folds=8):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if g.m>12:raise ValueError('Use the streaming sampler for larger grids')
    if theta is None:theta=study.read('op_policy.json')[kind+('2' if folds==2 else '')]
    q=[]
    for v in sg.split(g,X,folds=folds):
        z=poly(hm.history(v,P),kind)
        q.append(evaluate(z,theta,kind=='twirl'))
    return g,np.mean(q,axis=0)

@lru_cache(16)
def sparse_kernel(m,maxwt=2,angles=P[1:]):
    xi=hm.emitted(m,*angles[:2])
    ix=np.array([k for k in range(len(xi)) if k.bit_count()<=maxwt])
    Z=np.ascontiguousarray(np.stack([column(xi,*angles[2:],int(j)) for j in ix],1))
    tail=np.maximum(0.,1.-np.einsum('ij,ij->i',Z,Z))
    return ix,Z,tail
def sparse_poly(X,maxwt=2,angles=P[1:]):
    ix,Z,tail=sparse_kernel(X.m,maxwt,tuple(angles))
    u=hm_graph.phase(X.m)*X.a
    z=coeff(X,Z,u[ix])
    rho=(X.w**2)@tail
    z[0]+=(rho+max(0.,u@u-u[ix]@u[ix]))*X.r**2
    return z,rho

class FittedSampler:
    """Eight- or two-fold sampler for classical input rows. Builds no D x D table."""
    def __init__(self,X,bits,theta=None,folds=8):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1 or folds not in (2,8):
            raise ValueError('Supply at least 32 rows in the unit cube and use 2 or 8 folds')
        self.grid=Grid(X.shape[1],bits)
        if theta is None:theta=study.read('op_policy.json')['net'+('2' if folds==2 else '')]
        self.parts=[Sampler(hm.history(v,P),theta) for v in sg.split(self.grid,X,folds=folds)]
    def draw(self,rng):
        return self.parts[rng.integers(len(self.parts))].draw(rng)
