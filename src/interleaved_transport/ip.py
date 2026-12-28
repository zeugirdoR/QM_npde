"""Interleaved echoes. All arrays are in packed observation order unless called chain."""
from xc import Grid, Spec, ptr, lib, blend, score, dist, cumulative, newdraw, sectors, collapse, exact, bank
from pathlib import Path
from dataclasses import dataclass,replace,asdict
from functools import lru_cache
import time,sys,ctypes as ct,numpy as np,json
@dataclass(frozen=True)
class Pulse:
    mode:str='cz'
    a:float=.48
    u:float=1.
    K:int=2  # 0 means m
    t:float=1.
    def steps(self,g):return self.K or g.m
    def phase(self):return np.pi/2 if self.mode.endswith('s') else np.pi
def exchange(g,s,r,idx,V,inverse=False):
    assert V.flags.c_contiguous and V.dtype==float and V.shape==(len(idx),len(idx))
    lib().process(g.m,g.bits,-1-r,s.a,1.,s.u,len(idx),ptr(idx),ptr(V),int(inverse),int(s.mode=='deph'))
    return V
def block(g,s,r,idx,edge,ar,ai=None):
    exchange(g,s,r,idx,ar)
    if s.mode=='cz':ar*=1.-2.*(edge[:,None]%2)
    if s.mode=='cs':
        exchange(g,s,r,idx,ai)
        sign=(1.-2.*((edge//2)%2))[:,None]
        ar*=sign;ai*=sign
        odd=edge%2==1
        ar[odd],ai[odd]=-ai[odd],ar[odd]
        exchange(g,s,r,idx,ai,True)
    exchange(g,s,r,idx,ar,True)
    return ar,ai
def tables(g,s,ks=None):
    if s.mode in ('cross','walk','coord'):
        return {s.K:bank(g,Spec(s.mode,s.a,s.t,s.u,2))[s.mode]}
    if g.m>7:raise ValueError('Use the sampler for more than seven bits per row')
    ks=[s.K] if ks is None else ks
    out={k:np.empty((g.M**2,g.M)) for k in ks}
    for idx,physical,edge in sectors(g):
        n=len(idx);ar=np.eye(n);ai=np.zeros((n,n)) if s.mode=='cs' else None
        for r in range(max(k or g.m for k in ks)):
            if s.mode in ('cutz','cuts'):
                u,v=block(g,replace(s,mode='c'+s.mode[-1]),r,idx,edge,np.eye(n),np.zeros_like(ar) if s.mode=='cuts' else None)
                ar=(u*u if v is None else u*u+v*v)@ar
            else:
                assert s.mode in ('cz','cs','deph')
                block(g,s,r,idx,edge,ar,ai)
            for k in ks:
                if (k or g.m)==r+1:
                    prob=ar if s.mode not in ('cz','cs') else ar*ar if ai is None else ar*ar+ai*ai
                    out[k][physical]=collapse(g,physical,prob)
    for T in out.values():
        assert abs(T.sum(1)-1).max()<1e-10 and T.min()>-1e-12
        T.clip(0.,1.,out=T);T/=T.sum(1)[:,None]
    return out
def table(g,s):return tables(g,s)[s.K]
def cut(s):return replace(s,mode='cut'+s.mode[-1])
@lru_cache(None)
def windlib():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('ip_window.so')))
    I,F,P,H=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.stream.argtypes=[I,I,F,F,I,I,I,I,P,P,P,H,P,P];f.stream.restype=None
    f.stochastic.argtypes=[I,I,F,F,I,I,P,P,P,H];f.stochastic.restype=None
    return f
def stream(g,s,x,y,seed,forced=None,first=0):
    m=g.m;K=s.steps(g)
    if not 2<=m<=14 or K<1 or K>2 or s.mode not in ('cz','cs'):raise ValueError('Streaming requires K=1 or 2 and 2..14 address bits')
    x,y=(np.ascontiguousarray(t,np.int32) for t in (x,y));z=np.empty_like(x)
    assert x.shape==y.shape and x.ndim==1 and min(x.min(),y.min())>=0 and max(x.max(),y.max())<g.M
    if forced is not None:
        forced=np.ascontiguousarray(forced,np.int32);assert forced.shape==x.shape;mass=np.empty(len(x))
    windlib().stream(m,g.bits,s.a,s.u,K,first,2 if s.mode=='cz' else 1,len(x),ptr(x),ptr(y),ptr(z),int(seed),None if forced is None else ptr(forced),None if forced is None else ptr(mass))
    return z if forced is None else mass
def sample(g,s,x,y,seed,cdf=None):
    import xc
    if cdf is not None:return xc.draw(g,Spec('cz'),x,y,seed,cdf)
    if s.mode in ['cross','walk','coord']:return xc.draw(g,Spec(s.mode,s.a,s.t,s.u),x,y,seed)
    if s.mode=='deph':
        assert g.m<=14 and x.ndim==1 and x.shape==y.shape
        x,y=(np.ascontiguousarray(t,np.int32) for t in (x,y));z=np.empty_like(x)
        windlib().stochastic(g.m,g.bits,s.a,s.u,s.steps(g),len(x),ptr(x),ptr(y),ptr(z),int(seed))
        return z%g.M
    if s.mode.startswith('cut'):
        for r in range(s.steps(g)):
            z=stream(g,replace(s,mode='c'+s.mode[-1],K=1),x,y,seed+17991233*r,first=r)
            x,y=z%g.M,z//g.M
        return x
    return stream(g,s,x,y,seed)%g.M
def local(g,s,x,y,seed):
    from ipmom_local import rates
    from xc import windowlib
    r=np.ascontiguousarray(rates(g.m,s.a,s.steps(g),s.phase(),s.u,g.bits))
    x,y=(np.ascontiguousarray(t,np.int32) for t in (x,y));z=np.empty_like(x)
    assert g.m<=14 and x.ndim==1 and x.shape==y.shape
    windowlib().local(g.m,g.bits,ptr(r),len(x),ptr(x),ptr(y),ptr(z),int(seed))
    return z
def midpoint(g,s):
    # Markov probability kernels between successive fully dephased midpoint states.
    T=np.zeros((g.M**2,g.M))
    K=s.steps(g)
    for idx,physical,edge in sectors(g):
        n=len(idx);ar=exchange(g,s,0,idx,np.eye(n))**2
        for r in range(K):
            u=exchange(g,s,r,idx,np.eye(n),True)
            if r+1<K:exchange(g,s,r+1,idx,u)
            ar=(u*u)@ar
        T[physical]=collapse(g,physical,ar)
    assert T.min()>=0 and abs(T.sum(1)-1).max()<1e-10
    return T
def local_exact(P,g,s):
    from ipmom_local import rates
    from xc import controls
    p=np.atleast_2d(P);J=(p[:,:,None]*p[:,None,:]).reshape(len(p),-1).T.copy()
    a=J.copy();b=J.copy()
    steps=list(zip(controls(g),rates(g.m,s.a,s.steps(g),s.phase(),s.u,g.bits)))
    for target,direction in [(a,steps),(b,reversed(steps))]:
        for (x,y),r in direction:
            delta=r*(target[y]-target[x]);target[x]+=delta;target[y]-=delta
    return (.5*(a+b)).T.reshape(len(p),g.M,g.M).sum(1)
@lru_cache(None)
def policy(n,fine):
    f='ip_fine_cal.json' if fine else 'ip_calibration.json'
    rules=json.loads(Path(__file__).with_name(f).read_text())['policy']
    return rules[str(min(map(int,rules),key=lambda j:abs(np.log(j/n))))]
def parameters(g,n,key):
    if g.m>7 and g.m!=12:raise ValueError('Use up to seven address bits, or twelve for the fine calibration')
    rule=policy(n,g.m==12)
    if key in ('mid','local') and key not in rule:key='multi'
    d,l=rule[key];return Pulse(**d),l
def fit(g,X,s,l,key,shots,seed,cache=None):
    ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/len(ids)
    if l==0:return p
    if shots is None:
        if g.m>7:raise ValueError('Exact tables are limited to seven address bits')
        if key=='local':q=local_exact(p,g,s)[0]
        else:q=exact(p,midpoint(g,s) if key=='mid' else table(g,s))
    else:
        if not isinstance(shots,int) or shots<1:raise ValueError('Need a positive integer pair count')
        x,y=newdraw(ids,shots,seed+701113);sd=seed+411849
        if key=='local':z=local(g,s,x,y,sd)
        else:
            if cache is None and (key=='mid' or (s.mode in ('cz','cs') and s.steps(g)>2)):
                if g.m>7:raise ValueError('Use the compact grid for midpoint masks or K > 2')
                cache=cumulative(midpoint(g,s) if key=='mid' else table(g,s))
            z=sample(g,s,x,y,sd,cache)
        q=np.bincount(z,minlength=g.M)/shots
    return blend(p,q,l)
def estimate(X,bits=2,key='multi',shots=65536,seed=912373):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)==0 or not isinstance(bits,int) or bits<1:raise ValueError('Supply finite rows on a positive dyadic grid in at least two dimensions')
    g=Grid(X.shape[1],bits);s,l=parameters(g,len(X),key)
    return g,fit(g,X,s,l,key,shots,seed)
def program(X,bits,rng,key='multi'):
    from ip_gate.build import circuit,draw_masks
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)==0 or not isinstance(bits,int) or bits<1:raise ValueError('Bad input grid')
    g=Grid(X.shape[1],bits);s,l=parameters(g,len(X),key)
    if key=='local' or s.mode in ('walk','cross','coord'):raise ValueError('Select a quantum circuit')
    x,y=map(int,g.labels(X[rng.integers(len(X),size=2)]))
    mode='mid' if key=='mid' else 'stages' if key=='cut' else 'deph' if s.mode=='deph' else 'coherent'
    K=s.steps(g);masks=draw_masks(g.m,K,mode,rng)
    return x,y,l,circuit(x,y,g.m,bits,s.a,s.u,K,s.phase(),masks)
