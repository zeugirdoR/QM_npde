"""Early/late controlled phases, arbitrary measured data and exact readout."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct
import numpy as np
import recombine as rc,dynamic as dy,signed as sg,twopop as tp,study,hm_graph
from roots import Grid
@lru_cache(None)
def lib():
    L=ct.CDLL(str(Path(__file__).resolve().with_name('libhm.so')))
    p,i,d=ct.c_void_p,ct.c_int,ct.c_double
    L.compile_map.argtypes=[i,d,d,p,p,p]
    L.moments.argtypes=[i,i,p,p,p,p,p]
    L.onerow.argtypes=[i,i,d,d,p,p]
    for func in (L.compile_map,L.moments,L.onerow):func.restype=None
    return L
def emitted(m,beta,delta):
    return dy.paths(m,beta,delta,m)[0]*hm_graph.phase(m)
class Data:
    def __init__(self,F,v,s):
        self.m=F.m;self.r=F.r;self.v=v;self.s=s
        self.c=F.c;self.sn=F.s
        self.a,self.w=dy.fields(F,v,s)
    def inverse(self,u):
        y=u.copy()
        for j in reversed(range(self.m)):
            i=1<<j;l=slice(0,None,i*2);h=slice(i,None,i*2)
            c=self.c[...,h];s=self.sn[...,h];a=y[...,l];b=y[...,h]
            a[:],b[:]=c*a-s*b,c*b+s*a
        return y
def batch(items):
    x=object.__new__(Data);x.m=items[0].m
    for k in ('r','c','sn','a','w','v','s'):
        setattr(x,k,np.stack([getattr(t,k) for t in items]))
    return x
class Compiled:
    def __init__(self,m,beta,delta,gamma,eta):
        self.m=m;D=1<<m
        if m>14:raise ValueError('Use the streaming sampler for larger widths')
        self.phase=hm_graph.phase(m)
        xi=emitted(m,beta,delta)
        self.Z=np.empty((D,D));self.gram=np.zeros((D,m))
        lib().compile_map(m,gamma,eta,*[x.ctypes.data for x in (xi,self.Z,self.gram)])
    def laws(self,X,extra=False):
        assert X.m==self.m
        w=X.w;r=X.r
        a=self.phase*X.a
        lam=a@self.Z.T
        q=np.empty_like(w)
        n=w.size//len(self.Z)
        assert all(z.flags.c_contiguous and z.dtype==np.float64 and z.shape==w.shape for z in (w,r,X.c,X.sn))
        lib().moments(self.m,n,*[x.ctypes.data for x in (self.gram,X.c,X.sn,w,q)])
        base=(a*a).sum(-1,keepdims=True)*r*r+q
        y=X.inverse(w*lam);cross=2*r*y
        out=dict(net=tp.normalize(base+cross))
        if extra:
            h=a[...,:1];z=X.inverse(w*self.Z[:,0])
            M=np.linalg.norm(a,axis=-1,keepdims=True)
            u=y/M;mass=(w*w).sum(-1,keepdims=True)
            mu=mass-(u*u).sum(-1,keepdims=True)
            out.update(reference=tp.normalize(base),return_only=tp.normalize(base+2*h*r*z),
                       surrogate=tp.normalize((M*r+u)**2+mu*r*r),reverse=tp.normalize(base-cross))
        return out
@lru_cache(24)
def compiled(m,*angles):return Compiled(m,*angles)
def history(v,cfg):
    return Data(*rc.make(v,cfg)[:3])
def predict(v,cfg,kind='net'):
    if kind in ('deph','off','scalar'):return rc.predict(v,cfg,'net' if kind=='off' else kind)
    X=history(v,cfg)
    if kind=="filter":return fast_filter(X,cfg[1:])
    return compiled(X.m,*cfg[1:]).laws(X,kind!='net')[kind]
def fit(X,bits,kind='net',cfg=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if cfg is None:
        policies=study.read('hm_policy.json');cfg=policies.get(kind,policies['net'])
    return g,np.mean([predict(v,cfg,kind) for v in sg.split(g,X)],axis=0)
def row(m,k,xi,gamma,eta):
    assert 0<k<(1<<m) and xi.shape==(1<<m,) and xi.flags.c_contiguous and xi.dtype==np.float64
    z=np.empty_like(xi)
    lib().onerow(m,int(k),gamma,eta,xi.ctypes.data,z.ctypes.data)
    return z
class Sampler:
    """Exact top-down simulator. No precomputed D by D array."""
    def __init__(self,X,angles):
        self.X=X;m=X.m
        beta,delta,self.g,self.e=angles
        self.xi=emitted(m,beta,delta)
        self.a=hm_graph.phase(m)*X.a
        self.levels=[np.zeros(1<<m)]
        for i in range(m):
            d=1<<i
            self.levels.append(self.levels[-1][::2]+self.levels[-1][1::2]+X.w[d::2*d]**2)
    def draw(self,rng=None,force=None):
        X=self.X;y=self.a.copy();p=0;path_prob=1.
        for i in reversed(range(X.m)):
            k=p+(1<<i)
            z=row(X.m,k,self.xi,self.g,self.e)*X.w[k]
            c=X.c[k];s=X.sn[k]
            left=c*y-s*z;right=s*y+c*z
            l=left@left+self.levels[i][p>>i];r=right@right+self.levels[i][k>>i]
            if l+r<=0:
                if force is None:raise ArithmeticError('empty branch')
                return force,0.
            choose=(rng.random()*(l+r)>=l) if force is None else bool(force&(1<<i))
            if choose:p=k;y=right;path_prob*=r/(l+r)
            else:y=left;path_prob*=l/(l+r)
        return p,path_prob

@lru_cache(16)
def signature(m,beta,delta,gamma,eta):
    """Return-to-zero character, no dense map."""
    import turns
    return turns.walsh(emitted(m,beta,delta)*dy.paths(m,gamma,eta,m)[0])*np.sqrt(1<<m)
def fast_filter(X,angles,diagnose=False):
    z=X.inverse(X.w*signature(X.m,*angles))
    h=X.a[0];mass=X.w@X.w;residual=max(0.,mass-z@z)
    p=tp.normalize((h*X.r+z)**2+(1.-h*h-z@z)*X.r**2)
    return (p,residual+np.linalg.norm(X.a[1:])*np.sqrt(residual)) if diagnose else p
