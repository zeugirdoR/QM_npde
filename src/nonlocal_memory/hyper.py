"""Four-fold, overlapping signed parity readout on a nonlocal phase memory."""
import numpy as np, ctypes as ct,json
from dataclasses import dataclass,replace,asdict
from functools import lru_cache
from pathlib import Path
from roots import Grid,fwht
import model
from turns import walsh
from math import pi
HERE=Path(__file__).resolve().parent
@dataclass(frozen=True)
class Rule:
    method:str='coh'
    tau:float=1.
    phi:float=pi/3
    eta:float=pi/3
    base:float=.75
    gain:float=2.
    graph:str='structured'
def matrix(phi,eta,kind='structured',m=3):
    a,b=np.indices((m,m))
    if kind=='structured':sig=1.-2*((a+b+a*b+1)%2)
    elif kind=='random':sig=np.random.default_rng(71541+m).choice([-1.,1.],size=(m,m))
    else:raise ValueError(kind)
    return np.where((a==b)[...,None],phi,eta*sig[...,None]*np.array([1.,-1.,1.])).reshape(m,3*m)
def edges(G,t):
    return [(4*a,4*(j//3)+1+j%3,v*(-1)**((t>>(j%3))&1)) for a,row in enumerate(G) for j,v in enumerate(row)]
@lru_cache(None)
def core():
    f=ct.CDLL(str(HERE/'libhyper.so')).run
    i,p=ct.c_int,ct.c_void_p
    f.argtypes=[i,p,p,i,i,ct.c_uint64,p,p];f.restype=None
    return f
def run(x,G,shots,seed=1,deph=False,raw=False):
    x=np.ascontiguousarray(x,dtype=float);G=np.ascontiguousarray(G,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(3,4) or G.shape!=(3,9) or not np.isfinite(x).all() or not np.isfinite(G).all():raise ValueError('Use (packets,3,4) angles and a (3,9) phase matrix')
    if type(shots)!=int or shots<0 or shots%8 or (raw and not shots) or shots>2**24:raise ValueError('Shots must be a positive multiple of eight, or zero for ideal means')
    out=np.zeros((len(x),3,3));words=np.empty((len(x),shots),np.int32) if raw else None
    if shots or not deph:core()(len(x),x.ctypes.data,G.ctypes.data,shots,int(deph),int(seed),out.ctypes.data,words.ctypes.data if raw else None)
    return (out,words) if raw else out
def parity(words):
    w=np.asarray(words)
    if w.ndim!=2 or w.shape[1]%8 or not w.shape[1] or w.min()<0 or w.max()>=4096:raise ValueError('Use a matrix of 12-bit outcomes in cyclic mask order')
    signs=np.array([-1,1,1,-1,1,-1,-1,1])[np.arange(w.shape[1])%8]
    z=1.-2*((w[:,:,None]>>np.arange(12))&1)
    v=np.einsum('isa,isb,s->iab',z[:,:,0::4]*z[:,:,2::4],z[:,:,1::4]*z[:,:,3::4],signs)/w.shape[1]
    return v*(1-np.eye(3))
@lru_cache(None)
def ordering(g):
    # Coarse Walsh scales first, then extent of coordinate support, then index.
    ids=np.arange(1,g.M)
    indices=(ids[:,None]>>(g.bits*np.arange(g.d)))&(g.B-1)
    v=ids[np.lexsort((ids,(indices!=0).sum(1),np.floor(np.log2(indices.max(1)))))]
    return np.pad(v,(0,(-len(v))%3)).reshape(-1,3)
def source(g,X):
    X=np.asarray(X,dtype=float)
    if len(X)<16 or not 2<=g.m<=16 or g.bits<1 or g.d<2:raise ValueError('Use at least 16 rows, d>=2 and 2 to 16 address bits')
    q=model.pilot(g,X)[1]
    v=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,4)],axis=1)
    v[0]=0.
    return q,walsh(np.sqrt(q)),v[ordering(g)],ordering(g)
def angles(src,r):return np.arctan(src[2]/r.tau)
def score_modes(src,r,shots,seed):
    x=angles(src,r)
    if r.method in ('coh','ideal','deph','random','hub'):
        G=matrix(r.phi,r.eta,r.graph)
        z=run(x,G,0 if r.method=='ideal' else shots,seed,2 if r.method=='hub' else int(r.method=='deph'))
        return z.sum(-1)/2
    y=np.sin(x);u=y[:,:,0]*y[:,:,2];v=y[:,:,1]*y[:,:,3]
    if r.method=='pair':return (u+v)/2
    if r.method=='self':return u*v
    if r.method=='quartic':return np.sin(r.phi)*np.sin(r.eta)**2/8*u*(v.sum(1,keepdims=True)-v)/2
    if r.method=='constant':return np.zeros_like(u)
    raise ValueError(r.method)
def decode(src,r,z):
    q,c,_,ids=src
    g=np.empty_like(c);g[ids]=np.clip(r.base+r.gain*z,0.,1.);g[0]=1.
    y=walsh(c*g)**2;return y/y.sum()
def fit(g,X,r,shots=64,seed=702):
    src=source(g,X)
    return decode(src,r,score_modes(src,r,shots,seed))
def fitted(n,key='coh'):
    p=json.loads((HERE/'hyper_policy.json').read_text())
    return Rule(**p[min(p,key=lambda k:abs(np.log(int(k)/n)))][key])
def estimate(X,bits=3,key='coh',shots=64,seed=702):
    X=np.asarray(X);g=Grid(X.shape[1],bits)
    return g,fit(g,X,key if isinstance(key,Rule) else fitted(len(X),key),shots,seed)
def programs(X,bits=3,key='coh',shots=64,seed=702):
    from hyper_gate.build import circuit
    X=np.asarray(X);g=Grid(X.shape[1],bits);r=key if isinstance(key,Rule) else fitted(len(X),key)
    if shots<=0 or shots%8 or r.method not in ['coh','deph','random','hub']:raise ValueError('Use a physical rule and positive multiples of eight shots')
    T=angles(source(g,X),r);G=matrix(r.phi,r.eta,r.graph)
    rng=np.random.default_rng(seed)
    for j,x in enumerate(T):
        for t in range(8):
            for _ in range(shots//8 if r.method in ('deph','hub') else 1):
                mask=int(rng.integers(4096)) if r.method=='deph' else (int(rng.integers(4096))&273 if r.method=='hub' else 0)
                yield j,t,1 if r.method in ('deph','hub') else shots//8,circuit(x.ravel(),4,edges(G,t),mask)
def from_words(X,words,bits=3,key='coh'):
    X=np.asarray(X);g=Grid(X.shape[1],bits);r=key if isinstance(key,Rule) else fitted(len(X),key)
    src=source(g,X);z=parity(words)
    if len(z)!=len(src[2]):raise ValueError('Supply all packets')
    return g,decode(src,r,z.sum(-1)/2)
