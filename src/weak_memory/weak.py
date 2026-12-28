"""Nonparametric density estimator with a weakly broken collective charge."""
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from functools import lru_cache
import ctypes as ct, numpy as np,json
from roots import Grid,fwht
from turns import walsh
import model
HERE=Path(__file__).resolve().parent
@dataclass(frozen=True)
class Rule:
    kind:str='coh'
    tau:float=1.
    g:float=.55
    d:float=.74
    e:float=.04
    base:float=.8
    gain:float=.5
    center:float=1.
    power:float=0.
@lru_cache(None)
def native():
    f=ct.CDLL(str(HERE/'libweak.so')).path;i,p,z=ct.c_int,ct.c_void_p,ct.c_double
    f.argtypes=[i,p,z,z,z,i,i,ct.c_uint64,p,p];f.restype=None
    return f
def run(theta,r,shots=64,seed=7421,raw=False):
    x=np.ascontiguousarray(theta,dtype=float);m=len(x)
    if x.shape!=(m,2) or m<3 or m%2==0 or not np.isfinite(x).all() or np.max(abs(x))>np.pi/2+1e-12:raise ValueError('Need an odd number of modes and two angles bounded by pi/2')
    if type(shots)!=int or shots%2 or not 2<=shots<2**24 or m*shots>=2**31 or not np.isfinite([r.g,r.d,r.e]).all():raise ValueError('Use positive even shot counts and finite angles')
    kind=['coh','deph','gap','bare'].index(r.kind)
    y=np.zeros(m);words=np.empty((shots,m),np.uint8) if raw else None
    native()(m,x.ctypes.data,r.g,r.d,r.e,shots,kind,int(seed),y.ctypes.data,words.ctypes.data if raw else None)
    return (y,words) if raw else y
def read_words(words):
    w=np.asarray(words)
    if w.ndim!=2 or not len(w) or len(w)%2 or w.min()<0 or w.max()>3 or w.dtype.kind not in 'iub':raise ValueError('Need one integer per pair and equal shots per orientation')
    return 1.-2.*(w>>1).mean(0)
@lru_cache(None)
def order(g):
    ids=np.arange(1,g.M);ix=(ids[:,None]>>(g.bits*np.arange(g.d)))&(g.B-1)
    return ids[np.lexsort((ids,(ix!=0).sum(1),np.floor(np.log2(ix.max(1)))))]
def source(g,X):
    X=np.asarray(X,float)
    if len(X)<16 or not 2<=g.m<=16 or g.bits<1 or g.d<2:raise ValueError('Use at least 16 rows, d>=2 and 2 to 16 address bits')
    p=model.pilot(g,X)[1];ids=order(g)
    v=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,2)],axis=1)
    return p,walsh(np.sqrt(p)),v[ids],ids
def angles(src,r):return np.arctan(src[2]/r.tau)
@lru_cache(None)
def tensor(g,d,e,derivative=False):
    # Input and output order in this calculation is |left,right>.
    c,s,C,S=np.cos(e),np.sin(e),np.cos(g),np.sin(g)
    U=np.array([[c,0,0,-s],[0,C,-1j*S,0],[0,-1j*S,C,0],[s,0,0,c]],complex)
    U*=np.exp(-.5j*d*np.array([1,-1,-1,1]))[:,None]
    D=np.array([[-s,0,0,-c],[0,0,0,0],[0,0,0,0],[c,0,0,-s]],complex)*np.exp(-.5j*d)
    I=np.eye(2);A=[I,np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    B=np.stack([np.kron(i,j) for i in A for j in A])
    O=np.stack([np.kron(i,I) for i in A]+[np.kron(I,i) for i in A])
    v=U@B@U.conj().T if not derivative else D@B@U.conj().T+U@B@D.conj().T
    return (np.einsum('ijk,lkj->il',O,v).real/4).reshape(2,4,4,4)
def exact(theta,r,linear=False,control='coh',history=False):
    # For two rounds every pair being acted upon has independent inputs.
    # First index selects which data half supplies charge wire B.
    x=np.asarray(theta);z=np.sin(x).prod(1);p=np.zeros((2,len(x),4))
    p[:,:,0]=1.;p[:,:,1]=np.cos(x).T;p[:,:,3]=z
    grad=np.zeros_like(p);out=[z]
    e=0. if linear else r.e;T=tensor(r.g,r.d,e)
    for j in [0,1]:
        if control=='deph' or (control=='gap' and j):p[:,:,1:3]=0.
        a=p[:,j:-1:2].copy();b=p[:,1+j::2].copy()
        def apply(T,a,b):
            return ((a[:,:,:,None]*b[:,:,None,:]).reshape(2,len(a[0]),16)@T.reshape(8,16).T).reshape(2,len(a[0]),2,4).transpose(2,0,1,3)
        if linear:
            da=grad[:,j:-1:2].copy();db=grad[:,1+j::2].copy()
            gt=apply(tensor(r.g,r.d,0.,True),a,b)+apply(T,da,b)+apply(T,a,db)
            grad[:,j:-1:2]=gt[0];grad[:,j+1::2]=gt[1]
        v=apply(T,a,b);p[:,j:-1:2]=v[0];p[:,j+1::2]=v[1]
        out.append((p[:,:,3]+(r.e*grad[:,:,3] if linear else 0.)).mean(0))
    return np.array(out) if history else out[-1]
def score(x,r,shots,seed):
    if r.kind in ('ideal','linear'):return exact(x,r,r.kind=='linear')
    if r.kind in ('local','agreement'):return np.sin(x).prod(1)+r.power*(1.-np.cos(x).prod(1))
    if not shots:return np.sin(x).prod(1) if r.kind=='bare' else exact(x,r,control=r.kind)
    return run(x,r,shots,seed)
def decode(src,r,z):
    p,c,_,ids=src;weights=np.ones_like(c)
    weights[ids]=np.clip(r.base+r.gain*(z-r.center*z.mean()),0.,1.)
    v=walsh(weights*c)**2
    return v/(v.sum())
def fit(g,X,r,shots=64,seed=7421):
    src=source(g,X);return decode(src,r,score(angles(src,r),r,shots,seed))
@lru_cache(None)
def fitted(n,key='coh'):
    rules=json.loads((HERE/'weak_policy.json').read_text())
    return Rule(**rules[min(rules,key=lambda j:abs(np.log(int(j)/n)))][key])
def setup(X,bits,key):
    X=np.asarray(X,float)
    if X.ndim!=2 or type(bits)!=int:raise ValueError('Use a numeric matrix and integer address bits')
    return Grid(X.shape[1],bits),X,key if isinstance(key,Rule) else fitted(len(X),key)
def estimate(X,bits=3,key='coh',shots=64,seed=7421):
    g,X,r=setup(X,bits,key);return g,fit(g,X,r,shots,seed)
def programs(X,bits=3,key='coh',shots=64,seed=7421):
    from weak_gate.build import circuit
    g,X,r=setup(X,bits,key);x=angles(source(g,X),r);m=len(x)
    if r.kind not in ['coh','deph','gap','bare'] or shots<=0 or shots%2:raise ValueError('Use a circuit method and an even positive shot count')
    rng=np.random.default_rng(seed)
    for k in (0,1):
        y=x[:,::1 if not k else -1].ravel().tolist()
        masked=r.kind in ['deph','gap']
        for h in range(shots//2 if masked else 1):
            masks=[int.from_bytes(rng.bytes((m+7)//8),'little') & ((1<<m)-1) if (r.kind=='deph' or (r.kind=='gap' and i==1)) else 0 for i in range(2)]
            yield k,1 if masked else shots//2,circuit(y,r.g,r.d,r.e,0 if r.kind=='bare' else 2,[] if r.kind=='bare' else masks)
def from_words(X,words,bits=3,key='coh'):
    g,X,r=setup(X,bits,key);src=source(g,X);z=read_words(words)
    if len(z)!=len(src[-1]):raise ValueError('Supply all modes')
    return g,decode(src,r,z)
