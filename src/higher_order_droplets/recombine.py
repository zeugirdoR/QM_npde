"""Coherent return of distinct histories in two independently loaded populations."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np
import dynamic as dy,twopop as tp,signed as sg,study,turns
from roots import Grid
@lru_cache(None)
def library():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('librc.so'))).rc
    f.argtypes=[ct.c_int]*3+[ct.c_void_p]*10;f.restype=None
    return f
def contract(F,a,w,angles,mode=7):
    angles=np.ascontiguousarray(np.atleast_2d(angles),float)
    if angles.shape[1]!=4:raise ValueError('Expected [birth, dependence, reverse birth, reverse dependence]')
    n,D=len(angles),len(F.r)
    a,w=[np.ascontiguousarray(np.broadcast_to(x,(n,D)),float) for x in (a,w)]
    Q,Qd,g,z=[np.zeros((n,D)) for _ in range(4)];c=np.zeros((n,1))
    library()(F.m,n,mode,*[x.ctypes.data for x in (F.c,F.s,angles,a,w,Q,Qd,g,c,z)])
    return Q,Qd,g,c,z
def laws(F,v,s,angles,extra=True):
    a,w=dy.fields(F,v,s);r=F.r;h=a[...,:1]
    Q,Qd,g,c,z=contract(F,a,w,angles,7 if extra else 3)
    base=(v*v).sum(-1,keepdims=True)*r*r
    cross=2*r*F.apply(w*g,True)
    out=dict(net=base+Q+cross,deph=base+Qd+2*c*r*s,scalar=base+s*s+2*c*r*s)
    if extra:
        launch=F.apply(w*z,True)
        out.update(reference=base+Q,return_only=base+Q+2*h*r*launch,reverse=base+Q-cross,
            filtered=(h*r+launch)**2+(1.-h*h-(launch*launch).sum(-1,keepdims=True))*r*r,
            no_ref_deph=base+Qd,matched_exchange=np.broadcast_to(base+s*s+2*h*r*s,Q.shape))
    return {k:tp.normalize(x) for k,x in out.items()}
def make(unit,cfg):
    t,*angles=cfg
    ax=tp.axis(unit,.93);F=dy.Frame(ax.r)
    v,s=dy.seed(ax,tp.target(unit,0),t)
    return F,v[0],s[0],angles
def predict(unit,cfg,kind='net'):return laws(*make(unit,cfg))[kind][0]
def program(unit,cfg):
    t,*angles=cfg
    r,b,seq=tp.program(unit,[.93,0,.01,t,0.,4])
    return r,b,seq,*angles
def fit(X,bits,kind='net',cfg=None):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or len(X)<32 or not np.all((0<=X)&(X<1)) or bits<1:raise ValueError('Use at least 32 rows in the unit cube')
    g=Grid(X.shape[1],bits)
    if cfg is None:cfg=study.read('rc_policy.json').get(kind,study.read('rc_policy.json')['net'])
    return g,np.mean([predict(v,cfg,kind) for v in sg.split(g,X)],axis=0)
