"""Unconditional density from interleaved directed exchanges of detail labels."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
import op,hm_graph,memory as hm,signed as sg,twopop as tp,study
from roots import Grid
THETA=.015
P=op.P
@lru_cache(None)
def lib():
    L=ct.CDLL(str(Path(__file__).resolve().with_name('libil.so')))
    i,d,p=ct.c_int,ct.c_double,ct.c_void_p
    L.prepare.argtypes=[i,d,p,p,p,p]
    L.exchange.argtypes=[i,i,i,d,p]
    L.execute.argtypes=[i,d,d,i,i,p,p,p,p,p]
    L.prepare.restype=L.exchange.restype=L.execute.restype=None
    return L
def ptr(v):
    assert v.dtype==np.float64 and v.flags.c_contiguous
    return v.ctypes.data
def sweep(x,angle,second=False,prob=False):
    D=len(x);assert x.shape==(D,D) and 4<=D<=4096 and D&(D-1)==0
    lib().exchange(D,int(prob),int(second),angle,ptr(x))
    return x
class Joint:
    def __init__(self,X,theta=THETA,angles=P[1:],Z=None):
        self.X=X
        if not 2<=X.m<=12:raise ValueError('Use 2..12 address bits for this exact dense implementation')
        if Z is None:Z=op.kernel(X.m,tuple(angles))
        self.D=D=1<<X.m;assert Z.shape==(D,D)
        self.x=np.empty((D,D));self.scratch=np.empty_like(self.x)
        u=hm_graph.phase(X.m)*X.a
        assert X.w.shape==X.c.shape==X.sn.shape==u.shape==(D,)
        lib().prepare(D,theta,*map(ptr,(Z,X.w,u,self.x)))
    def out(self,alpha,bridge,cycles=2,prob=False,raw=False):
        assert 0<=cycles<=100 and int(cycles)==cycles and np.isfinite([alpha,bridge]).all()
        q=np.zeros(self.D);X=self.X
        lib().execute(self.D,alpha,bridge,int(cycles),int(prob),*map(ptr,(X.c,X.sn,self.x,self.scratch,q)))
        return q if raw else tp.normalize(q)
    def channels(self,alpha,bridge,cycles=2):
        plus,minus,swap,both=[self.out(a,b,cycles) for a,b in [(alpha,bridge),(alpha,-bridge),(-alpha,bridge),(-alpha,-bridge)]]
        return dict(net=plus,even=(plus+minus+swap+both)*.25,flip=(plus+minus)*.5,
                    reverse=both,pop=self.out(alpha,bridge,cycles,True))
    def marginal(self):
        return np.einsum('ij,ij->i',self.scratch,self.scratch),np.einsum('ij,ij->j',self.scratch,self.scratch)
def fit(X,bits,kind='net',cfg=None,folds=8):
    X=np.asarray(X,float)
    if X.ndim!=2 or X.shape[1]<2 or bits<1 or len(X)<32 or folds not in [2,8] or not np.all((0<=X)&(X<1)):
        raise ValueError('Supply at least 32 independent unit-cube rows and use 2 or 8 folds')
    g=Grid(X.shape[1],bits)
    if g.m>12:raise ValueError('Explicit array limit is 12 address bits')
    if cfg is None:cfg=study.read('il_policy.json')['net']
    preds=[]
    for item in sg.split(g,X,folds=folds):
        C=Joint(hm.history(item,P))
        if kind in ('net','pop'):preds.append(C.out(*cfg,prob=kind=='pop'))
        elif kind=='off':preds.append(C.out(0.,0.,0))
        else:preds.append(C.channels(*cfg)[kind])
    return g,np.mean(preds,0)
