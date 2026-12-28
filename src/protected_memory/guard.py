"""Bell readout of conserved agreement and a changing contrast."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np,json
from dataclasses import dataclass,asdict,replace
from roots import Grid,fwht
from turns import walsh
import model
HERE=Path(__file__).resolve().parent
@dataclass(frozen=True)
class Rule:
    method:str='coh'
    tau:float=1.
    beta:float=.7
    gamma:float=.55
    L:int=3
    base:float=.8
    gain:float=.5
    power:float=0.
    joint:float=0.
@lru_cache(None)
def core():
    f=ct.CDLL(str(HERE/'libguard.so')).run;i,p,x=ct.c_int,ct.c_void_p,ct.c_double
    f.argtypes=[i,p,x,x,i,i,i,ct.c_uint64,p,p,p];f.restype=None
    return f
def matching(m,t):
    c=(2**t-1)%m
    return [((c+u)%m,(c-u)%m) for u in range(1,(m+1)//2)]
def analytic(x,r):
    a,b=np.sin(x).transpose(2,0,1);p=a*b;u=np.zeros_like(p);j=u.copy()
    if r.method in ('bare','formula','half','parity','static'):
        u=np.cos(x).prod(2)
    elif r.method=='gaps':
        t=np.sin(r.gamma)*np.sin(r.beta)*np.cos(r.beta)**(2*r.L-1)
        for i,k in matching(x.shape[1],r.L-1):
            u[:,i]=u[:,k]=t*a[:,i]*a[:,k]
            j[:,i]=t*b[:,i]*a[:,k];j[:,k]=t*b[:,k]*a[:,i]
    return np.stack((p,u,j),axis=1)
def run(x,r,shots=64,seed=100,raw=False,full=False):
    x=np.ascontiguousarray(x,dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(5,2) or not np.isfinite(x).all() or abs(x).max()>np.pi/2+1e-12:raise ValueError('Expected bounded angles [packets,5,2]')
    if not (type(shots)==int and 0<=shots<=2**24 and type(r.L)==int and 1<=r.L<=24 and np.isfinite([r.beta,r.gamma]).all()):raise ValueError('Check number of shots, angles, depth')
    method=r.method
    if method=='gaps' and r.L==1:method='coh'
    if method in ('exact','ideal'):shots=0;method='coh'
    if method in ('formula','parity','static'):shots=0
    if raw and shots==0:raise ValueError('Use finite shots for words')
    if full and (shots or method!='coh'):raise ValueError('Request a full law with exact coherent evaluation')
    if shots==0 and method!='coh':return analytic(x,r)
    mode=['coh','deph','gaps','bare'].index(method)
    if method=='gaps' and r.L==1:mode=0
    y=np.zeros((len(x),3,5));w=np.empty((len(x),shots),np.int32) if raw else None
    law=np.empty((len(x),32,32)) if full else None
    core()(len(x),x.ctypes.data,r.beta,r.gamma,r.L,shots,mode,int(seed),y.ctypes.data,w.ctypes.data if raw else None,law.ctypes.data if full else None)
    return (y,w) if raw else ((y,law) if full else y)
def read_words(words):
    v=np.asarray(words)
    if v.ndim!=2 or not v.shape[1] or v.min()<0 or v.max()>1023:raise ValueError('Supply a matrix of unsigned 10-bit words')
    z=(1-2*((v[:,:,None]>>np.arange(10))&1)).astype(float)
    q=z[:,:,::2];p=z[:,:,1::2]
    return np.stack([p.mean(1),q.mean(1),(p*q).mean(1)],axis=1)
@lru_cache(None)
def order(g):
    ids=np.arange(1,g.M);ix=(ids[:,None]>>(g.bits*np.arange(g.d)))&(g.B-1)
    v=ids[np.lexsort((ids,(ix!=0).sum(1),np.floor(np.log2(ix.max(1)))))]
    return np.pad(v,(0,(-len(v))%5)).reshape(-1,5)
def source(g,X):
    X=np.asarray(X,float)
    if len(X)<16 or not 2<=g.m<=16 or g.bits<1 or g.d<2:raise ValueError('Use at least 16 rows, d>=2 and 2 to 16 address bits')
    q=model.pilot(g,X)[1]
    v=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,2)],axis=1)
    v[0]=0.
    return q,walsh(np.sqrt(q)),v[order(g)],order(g)
def angles(src,r):return np.arctan(src[2]/r.tau)
def response(r,v):
    p,q,j=v.transpose(1,0,2)
    return p+r.power*(1-q)+r.joint*j
def decode(src,r,v):
    c=src[1];gain=np.empty_like(c)
    gain[src[3]]=np.clip(r.base+r.gain*response(r,v),0.,1.);gain[0]=1.
    q=walsh(gain*c)**2
    return q/q.sum()
def fit(g,X,r,shots=64,seed=100):
    src=source(g,X)
    if r.method=='connected':
        from guard_cone import moments
        if (g.M-1)%5:raise ValueError('Connected estimator expects a multiple of four address bits')
        v=moments(angles(src,r).reshape(-1,2),r.beta,r.gamma,r.L).reshape(3,-1,5).transpose(1,0,2)
    elif r.method=='four':
        z=np.stack([fwht(g.counts(u).astype(float))/np.sqrt(len(u)) for u in np.array_split(X,4)],axis=1)
        z[0]=0.;u=np.sin(np.arctan(z[src[-1]]/r.tau)).prod(2);v=np.stack((u,0*u,0*u),1)
    elif r.method=='ideal':
        from guard_means import exact
        v=exact(angles(src,r),r)
    else:v=run(angles(src,r),r,shots,seed)
    return decode(src,r,v)
def fitted(n,key='coh'):
    db=json.loads((HERE/'guard_policy.json').read_text())
    return Rule(**db[min(db,key=lambda j:abs(np.log(int(j)/n)))][key])
def setup(X,bits,key):
    X=np.asarray(X,float)
    if X.ndim!=2 or type(bits)!=int:raise ValueError('Use a numeric matrix and integer address bits')
    return Grid(X.shape[1],bits),X,key if isinstance(key,Rule) else fitted(len(X),key)
def estimate(X,bits=3,key='coh',shots=64,seed=100):
    g,X,r=setup(X,bits,key)
    return g,fit(g,X,r,shots,seed)
def programs(X,bits=3,key='coh',shots=64,seed=100):
    from guard_gate.build import circuit
    g,X,r=setup(X,bits,key)
    if r.method not in ['coh','gaps','deph','bare'] or shots<1:raise ValueError('Use a sampled rule')
    rng=np.random.default_rng(seed)
    for i,x in enumerate(angles(source(g,X),r)):
        for _ in range(shots if r.method in ['deph','gaps'] else 1):
            masks=rng.integers(0,32,size=r.L).tolist() if r.method in ['gaps','deph'] else [0]*r.L
            if r.method=='gaps':masks[-1]=0
            yield i,1 if r.method in ['gaps','deph'] else shots,circuit(x.ravel().tolist(),r.beta if r.method!='bare' else 0.,r.gamma if r.method!='bare' else 0.,r.L,masks)
def from_words(X,words,bits=3,key='coh'):
    g,X,r=setup(X,bits,key);src=source(g,X);v=read_words(words)
    if len(v)!=len(src[2]):raise ValueError('Missing packet')
    return g,decode(src,r,v)
