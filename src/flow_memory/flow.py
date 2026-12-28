"""Conservative, phased exchange on a hierarchy of density modes."""
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from functools import lru_cache
import ctypes as ct, numpy as np,json
from roots import Grid,fwht
from turns import walsh
import model
HERE=Path(__file__).resolve().parent
LAYOUTS=['cascade','tree','butterfly']
KINDS=['coh','deph','gap','bare']
@dataclass(frozen=True)
class Rule:
    kind:str='coh'
    tau:float=1.
    g:float=.25
    d:float=.74
    lam:float=1.5
    layout:str='cascade'
    base:float=.75
    gain:float=.5
    power:float=0.
    decoder:str='cap'
    center:float=0.
@lru_cache(None)
def native():
    lib=ct.CDLL(str(HERE/'libflow.so'));i,p,z=ct.c_int,ct.c_void_p,ct.c_double
    lib.draw.argtypes=[i,p,z,z,z,i,i,i,ct.c_uint64,p,p];lib.draw.restype=None
    lib.cap.argtypes=[i,i,p,p,p,p];lib.cap.restype=None
    lib.dense.argtypes=[i,p,z,z,z,i,ct.c_uint64,p,p];lib.dense.restype=None
    return lib
def run(theta,r,shots=64,seed=1921,raw=False):
    x=np.ascontiguousarray(theta,dtype=float);m=len(x)
    if x.shape!=(m,2) or m<2 or not np.isfinite(x).all() or np.max(abs(x))>np.pi/2+1e-12:raise ValueError('Need at least two modes and two angles per mode in [-pi/2,pi/2]')
    if type(shots)!=int or shots%2 or not 2<=shots<2**24 or m*shots>=2**31 or not np.isfinite([r.g,r.d,r.lam]).all():raise ValueError('Use positive even shot counts and finite angles')
    kind=KINDS.index(r.kind);layout=LAYOUTS.index(r.layout)
    if layout==2 and kind==0 and m>16:raise ValueError('Dense joint butterfly sampling limited to 16 modes. Use exact means or exported circuits.')
    y=np.zeros(m);words=np.empty((shots,m),np.uint8) if raw else None
    if layout==2 and kind==0:
        native().dense(m,x.ctypes.data,r.g,r.d,r.lam,shots,int(seed),y.ctypes.data,words.ctypes.data if raw else None)
    else:native().draw(m,x.ctypes.data,r.g,r.d,r.lam,shots,kind,layout,int(seed),y.ctypes.data,words.ctypes.data if raw else None)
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
@lru_cache(32)
def layers(m,layout):
    if layout not in LAYOUTS:raise ValueError(layout)
    ans=[]
    for t in range((m-1).bit_length()):
        q=1<<t;step=1 if layout=='butterfly' else q//2 if layout=='cascade' and t%2 else q
        i=np.arange(0,m-q,step);i=i[(i&q)==0];ans.append((i,i+q))
    return ans
def exact(theta,r,control='coh',history=False):
    x=np.asarray(theta);s=np.sin(x);u=s.prod(1)
    z=np.broadcast_to(u,(2,len(x))).copy()
    w=np.cos(x[:,::-1]).T*np.exp(1j*r.lam*s.T**2)
    out=[u];c,v=np.cos(r.g),np.sin(r.g);h,t=np.cos(r.d),np.sin(r.d)
    for k,(i,j) in enumerate(layers(len(x),r.layout)):
        a,b=z[:,i],z[:,j]
        if control=='deph' or (control=='gap' and k):
            dz=v*v*(b-a)
        else:
            p,q=w[:,i],w[:,j]
            dz=v*v*(b-a)+c*v*(p*q.conj()).imag
            w[:,i]=c*p*(h+1j*t*b)+v*q*(t-1j*h*a)
            w[:,j]=c*q*(h+1j*t*a)+v*p*(t-1j*h*b)
        z[:,i],z[:,j]=a+dz,b-dz
        if history:out.append(z.mean(0))
        if control=='first':break
    return np.array(out) if history else z.mean(0)
def score(x,r,shots,seed):
    if r.kind in ['ideal','first','mix']:
        return exact(x,r,{'ideal':'coh','first':'first','mix':'deph'}[r.kind])
    if r.kind in ['local','agreement']:
        u=np.sin(x);z=u.prod(1)
        if r.kind=='local':z+=r.power*(u*u).mean(1)
        return z
    if not shots:return np.sin(x).prod(1) if r.kind=='bare' else exact(x,r,r.kind)
    return run(x,r,shots,seed)
def cap(z,base,gain):
    z,b,g=(np.ascontiguousarray(a,dtype=float).ravel() for a in (z,base,gain))
    if not len(z) or len(b)!=len(g) or not np.isfinite(z).all() or not (np.isfinite(g)&(g>=0)&(b>=0)&(b<=1)).all():raise ValueError('Invalid projection parameters')
    y=np.empty((len(b),len(z)))
    native().cap(len(z),len(b),z.ctypes.data,b.ctypes.data,g.ctypes.data,y.ctypes.data)
    if abs(y.mean(1)-b).max()>1.e-10:raise ArithmeticError('Failed budget projection')
    return y
def weights(z,r):
    if r.decoder=='raw':return (1.+z)*.5
    if r.decoder=='cap':return cap(z,r.base,r.gain)[0]
    if r.decoder=='clip':return np.clip(r.base+r.gain*(z-r.center*z.mean()),0.,1.)
    raise ValueError(r.decoder)
def decode(src,r,z):
    p,c,_,ids=src;w=np.ones_like(c);w[ids]=weights(z,r)
    v=walsh(w*c)**2
    return v/v.sum()
def fit(g,X,r,shots=64,seed=1921):
    src=source(g,X);return decode(src,r,score(angles(src,r),r,shots,seed))
@lru_cache(None)
def fitted(n,key='coh'):
    rules=json.loads((HERE/'flow_policy.json').read_text())
    return Rule(**rules[min(rules,key=lambda j:abs(np.log(int(j)/n)))][key])
def setup(X,bits,key):
    X=np.asarray(X,float)
    if X.ndim!=2 or type(bits)!=int:raise ValueError('Use a numeric matrix and integer address bits')
    return Grid(X.shape[1],bits),X,key if isinstance(key,Rule) else fitted(len(X),key)
def estimate(X,bits=3,key='coh',shots=64,seed=1921):
    g,X,r=setup(X,bits,key);return g,fit(g,X,r,shots,seed)
def programs(X,bits=3,key='coh',shots=64,seed=1921):
    from flow_gate.build import circuit
    g,X,r=setup(X,bits,key);x=angles(source(g,X),r);m=len(x)
    if r.kind not in KINDS or type(shots)!=int or shots<=0 or shots%2:raise ValueError('Use a circuit method and an even positive shot count')
    rng=np.random.default_rng(seed);L=0 if r.kind=='bare' else (m-1).bit_length()
    for k in (0,1):
        y=x[:,::1 if not k else -1]
        mask=r.kind in ['deph','gap']
        for h in range(shots//2 if mask else 1):
            masks=[int.from_bytes(rng.bytes((m+7)//8),'little') & ((1<<m)-1) if (r.kind=='deph' or (r.kind=='gap' and i)) else 0 for i in range(L)]
            yield k,1 if mask else shots//2,circuit(y.ravel().tolist(),(r.lam*np.sin(y[:,0])**2).tolist(),r.g,r.d,r.layout,L,masks)
def from_words(X,words,bits=3,key='coh'):
    g,X,r=setup(X,bits,key);src=source(g,X);z=read_words(words)
    if len(z)!=len(src[-1]):raise ValueError('Supply all modes')
    return g,decode(src,r,z)
