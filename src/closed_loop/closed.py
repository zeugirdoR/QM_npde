"""Cyclic controlled exchanges on whole categorical coordinates."""
from roots import Grid
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from functools import lru_cache
import ctypes as ct,numpy as np,json,time,sys
from math import pi
@dataclass(frozen=True)
class Rule:
    mode:str='coh'
    g:int=4
    a:float=.55
    u:float=1.
    phi:float=pi/2
    L:int=1
MODES=['coh','cut','deph','mid','swap','shuffle','open']
@lru_cache(None)
def native():
    f=ct.CDLL(str(Path(__file__).with_name('loop.so').resolve())).cycle
    i,x,p,h=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.argtypes=[i,i,i,x,x,x,i,i,i,p,p,h,p];f.restype=i
    return f
def run(grid,s,groups,seed=18,probs=False):
    g=s.g
    X=np.ascontiguousarray(groups,np.int32)
    if not (2<=g and g%2==0 and grid.d>=2 and 1<=grid.bits<=12 and grid.m<=20 and (g//2)*grid.d<=30 and X.ndim==2 and X.shape[1]==g and len(X) and 0<=X.min()<=X.max()<grid.M):raise ValueError('Check group and grid sizes, input range and layout')
    if not np.isfinite([s.a,s.u,s.phi]).all() or s.u<0 or s.L<1 or (s.mode in ('swap','shuffle') and not 0<=s.a<=1):raise ValueError('Invalid rule')
    if probs and (len(X)!=1 or s.mode not in ('coh','open') or g//2*grid.d>22):raise ValueError('One small coherent group for probabilities')
    Y=np.empty_like(X);w=np.zeros(1<<(g//2*grid.d)) if probs else None
    code=native()(g,grid.d,grid.bits,s.a,s.u,s.phi,s.L,MODES.index(s.mode),len(X),X.ctypes.data,Y.ctypes.data,seed,w.ctypes.data if probs else None)
    if code:raise ValueError('Reference simulator limited to 23 active switches in a group')
    return w if probs else Y
def grouped(ids,B,seed):
    if B<=0 or not len(ids) or B%len(ids):raise ValueError('Use whole balanced passes')
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.permutation(ids) for _ in range(B//len(ids))])
def score(q,w):return np.sqrt(np.maximum(0.,1.-np.sum(np.sqrt(np.maximum(q,0))*w,axis=-1)))
def blend(p,q,l):return (1-l)*p+l*q
@lru_cache(None)
def policy(n):
    db=json.loads(Path(__file__).with_name('loop_cal.json').read_text())['policy']
    key=min(map(int,db),key=lambda j:abs(np.log(j/n)))
    return db[str(key)]
def fitted(n,key):
    spec,l=policy(n)[key]
    return Rule(**spec),l
def fit(grid,X,s,l,budget,seed):
    if not 0<=l<=1 or budget%s.g or len(X)%s.g:raise ValueError('Use a blend in [0,1] and whole groups')
    ids=grid.labels(X).astype(np.int32);p=np.bincount(ids,minlength=grid.M)/len(ids)
    bg=grouped(ids,budget,seed+155819).reshape(-1,s.g)
    return blend(p,np.bincount(run(grid,s,bg,seed+1390259).ravel(),minlength=grid.M)/budget,l)
def design(X,bits,key):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not len(X) or X.shape[1]<2 or type(bits)!=int or bits<1 or X.shape[1]*bits>20:raise ValueError('Use 2 to 20 address bits on two or more coordinates')
    grid=Grid(X.shape[1],bits);s,l=fitted(len(X),key)
    return X,grid,s,l
def estimate(X,bits=3,key='coh4',budget=65536,seed=77403):
    X,grid,s,l=design(X,bits,key)
    return grid,fit(grid,X,s,l,budget,seed)
def programs(X,bits=3,key='coh4',budget=65536,seed=77403,physical_rows=False):
    from loop_gate.build import circuit,draw_masks
    X,grid,s,l=design(X,bits,key)
    if s.mode not in ('coh','cut','mid','deph') or budget%s.g or len(X)%s.g:raise ValueError('Use whole groups and a circuit rule')
    bg=grouped(grid.labels(X),budget,seed+155819);rng=np.random.default_rng(seed+1390259)
    for v in bg.reshape(-1,s.g):
        m=draw_masks(s.g//2,grid.d,s.L,'coherent' if s.mode=='coh' else s.mode,rng)
        rows=list(map(int,v))
        yield rows,l,circuit(rows,bits,grid.d,s.a,s.u,s.phi,s.L,m,physical_rows)
