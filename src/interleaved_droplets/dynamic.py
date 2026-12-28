"""Coherent, history-dependent correlation directions after independent exchange."""
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import ctypes as ct
import numpy as np
import twopop as tp, signed as sg, study, turns
from roots import Grid
@lru_cache(None)
def library():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libdy.so'))).marginal
    f.argtypes=[ct.c_int]*2+[ct.c_void_p]*7;f.restype=None
    return f
class Frame:
    def __init__(self,r):
        self.r=r;D=len(r);self.m=D.bit_length()-1
        assert D==1<<self.m and self.m<=28
        self.c=np.ones(D);self.s=np.zeros(D);x=r.copy()
        for j in range(self.m):
            i=1<<j;l=slice(0,None,i*2);h=slice(i,None,i*2)
            z=np.hypot(x[l],x[h])
            np.divide(x[l],z,out=self.c[h],where=z>0)
            np.divide(x[h],z,out=self.s[h],where=z>0)
            x[l]=z
    def apply(self,v,inv=False):
        x=v.copy()
        for j in (reversed(range(self.m)) if inv else range(self.m)):
            i=1<<j;l=slice(0,None,i*2);h=slice(i,None,i*2)
            c=self.c[h];s=(-1 if inv else 1)*self.s[h]
            a=x[...,l];b=x[...,h]
            a[:],b[:]=c*a+s*b,c*b-s*a
        return x
def paths(m,beta,delta,L):
    # Each conditional birth angle depends on the previous output bit.
    D=1<<m
    beta,delta,L=np.broadcast_arrays(*[np.atleast_1d(z) for z in (beta,delta,L)])
    assert np.all((L>=0)&(L<=m))
    xi=np.zeros((len(beta),D));xi[:,0]=1.
    for i in range(m):
        d=1<<i;on=L>i
        for p in range(1+(i>0)):
            sl=slice(p*d//2,(p+1)*d//2 if i else 1);out=slice(d+sl.start,d+sl.stop)
            angle=(beta+delta*p)*on
            xi[:,out]=xi[:,sl]*np.sin(angle)[:,None]
            xi[:,sl]*=np.cos(angle)[:,None]
    return xi
def moments(F,w,a,xi):
    W,A,Xi=(np.ascontiguousarray(x,dtype=np.float64) for x in np.broadcast_arrays(w,a,xi))
    n,D=W.shape;Q=np.empty_like(W);M=np.empty_like(W)
    library()(D,n,*[x.ctypes.data for x in (F.c,F.s,W,A,Xi,Q,M)])
    return Q,M
def fields(F,v,s):
    a=F.apply(v);w=F.apply(s)
    assert np.max(abs(w[...,0]))<1e-10
    w[...,0]=0.
    return a,w
def laws(F,v,s,xi,extra=False):
    a,w=fields(F,v,s)
    Q,M=moments(F,w,a,xi)
    r=F.r;ref=(v*v).sum(-1,keepdims=True)*r**2
    base=ref+Q;signal=2*r*M
    vac=2*r*s*(a[...,:1]*xi[:,:1])
    out=dict(net=tp.normalize(base+signal),deph=tp.normalize(base),residual=tp.normalize(base+vac))
    if extra:
        scale=xi[:,:1]
        out.update(no_growth=tp.normalize(np.broadcast_to(ref+s*s+2*r*s*a[...,:1],base.shape)),
            reverse=tp.normalize(base-signal),
            flat=tp.normalize(ref+s*s+2*r*s*np.sum(xi*a,axis=-1,keepdims=True)),
            damp=tp.normalize(ref+s*s+vac),
            simple=tp.normalize((a[...,:1]*r+scale*s)**2+
                    (1.-a[...,:1]**2-scale**2*(s*s).sum(-1,keepdims=True))*r**2))
    return out
def seed(axis,b,t,ridge=.01,sweeps=4):
    t=np.atleast_1d(t)
    params=np.array([(ridge,z,0.,sweeps) for z in t])
    z,V,S,_,*_=tp.run(axis,b,params,True)
    return V+z[:,None]*axis.r,S
def layer_count(m,d):return m if d==0 else min(m,int(d))
def make(unit,cfg):
    # cfg = [exchange time, birth angle, increment, active bits (0 = all)]
    t,beta,delta,d=cfg
    ax=tp.axis(unit,.93);F=Frame(ax.r);b=tp.target(unit,0)
    v,s=seed(ax,b,t);L=layer_count(F.m,d)
    return F,v[0],s[0],paths(F.m,beta,delta,L)
def predict(unit,cfg,kind='net'):return laws(*make(unit,cfg),extra=True)[kind][0]
def program(unit,cfg):
    t,beta,delta,d=cfg
    r,b,seq=tp.program(unit,[.93,0,.01,t,0.,4])
    return r,b,seq,beta,delta,layer_count(len(r).bit_length()-1,d)
def fit(X,bits,kind='net',cfg=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if cfg is None:cfg=study.read('dy_policy.json')[kind]
    return g,np.mean([predict(v,cfg,kind) for v in sg.split(g,X)],axis=0)

def draw_one(F,v,s,xi,rng):
    """Exact conditional sampler. One draw uses no D by D array or rejection."""
    xi=np.asarray(xi).reshape(-1)
    a,w=fields(F,v,s);p=a*a+(w@w)*xi**2
    j=rng.choice(len(p),p=p/p.sum())
    signs=np.ones(len(p));step=1
    while step<len(p):
        signs[step:2*step]=(-1. if j & step else 1.)*signs[:step]
        step*=2
    col=a[j]*F.r+xi[j]*F.apply(signs*w,inv=True)
    cond=col**2
    return rng.choice(len(p),p=cond/cond.sum())
