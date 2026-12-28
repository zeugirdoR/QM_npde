"""Full-group simulation with all labels read and counted. Use unit-cube observations."""
from roots import Grid
from pathlib import Path
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
import ctypes as ct,numpy as np,json,sys,time
@dataclass(frozen=True)
class Rule:
    mode:str='pi'
    g:int=4
    a:float=.65
    u:float=0.
    c:float=.5
    def phi(self):return 0. if self.mode=='none' else np.pi/2 if self.mode.endswith('half') else np.pi
modes=['pi','half','mid','deph','cut','mid_half','cut_half','none']
@lru_cache(None)
def core():
    f=ct.CDLL(str(Path(__file__).with_name('alternate.so').resolve()))
    i,x,p,h=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.alt.argtypes=[i,i,i,x,x,x,i,i,p,p,h,p,p];f.alt.restype=None
    f.group.argtypes=[i,i,i,x,x,i,i,p,p,h,p,p];f.group.restype=None
    return f
def ptr(x):return x.ctypes.data
def run(grid,rule,X,seed=52,forced=None):
    g=rule.g
    X=np.ascontiguousarray(X,np.int32)
    if not 2<=g<=8 or grid.m>20 or grid.bits<1 or grid.d<2 or X.ndim!=2 or X.shape[1]!=g or X.size<1 or not(0<=X.min()<=X.max()<grid.M):raise ValueError('Check group sizes, input labels and grid')
    if not np.isfinite([rule.a,rule.u,rule.c,rule.a*rule.c]).all() or min(rule.a,rule.u)<0:raise ValueError('Invalid settings')
    out=np.empty_like(X)
    if rule.mode in ('pair','perm','walk','vertical_pi','vertical_half'):
        mode={'pair':4,'perm':5,'walk':6,'vertical_pi':0,'vertical_half':1}[rule.mode]
        if forced is not None or (mode>=4 and rule.a>1):raise ValueError('Use sampling with valid settings')
        core().group(grid.m,grid.bits,g,rule.a,rule.u,mode,len(X),ptr(X),ptr(out),int(seed),None,None)
    else:
        mode=modes.index(rule.mode)
        if forced is not None:
            forced=np.ascontiguousarray(forced,np.int32);mass=np.empty(len(X))
            if forced.shape!=X.shape or mode not in [0,1,3,7] or not(0<=forced.min()<=forced.max()<grid.M):raise ValueError('Invalid forced outcome')
        core().alt(grid.m,grid.bits,g,rule.a,rule.u,rule.c,mode,len(X),ptr(X),ptr(out),int(seed),None if forced is None else ptr(forced),None if forced is None else ptr(mass))
        if forced is not None:return mass
    if out[0,0]<0:raise ArithmeticError('Zero probability sampled')
    return out
def group_input(ids,B,seed,iid=False):
    rng=np.random.default_rng(seed)
    if iid:return ids[rng.integers(len(ids),size=B)]
    if B%len(ids):raise ValueError('Balanced sampling uses whole passes over the data')
    return np.concatenate([rng.permutation(ids) for _ in range(B//len(ids))])
def score(q,w):return np.sqrt(np.maximum(0.,1.-np.sum(np.sqrt(np.maximum(q,0))*w,axis=-1)))
def blend(p,q,l):return (1-l)*p+l*q
@lru_cache(None)
def policy(n,iid=False):
    base='alt_study'  # calibrated with balanced observations
    db=json.loads(Path(__file__).with_name(base+'_cal.json').read_text())['policy']
    key=min(map(int,db),key=lambda j:abs(np.log(j/n)))
    return db[str(key)]
def fitted(n,key,iid=False):
    if key=='deph8':
        db=json.loads(Path(__file__).with_name('alt_confirm.json').read_text())['policy']
        _,spec,l=db[str(min(map(int,db),key=lambda j:abs(np.log(j/n))))]
        return Rule(**spec),l
    if key=='transfer8':
        s,l=fitted(n,'coh4',iid)
        return replace(s,g=8),l
    spec,l=policy(n,iid)[key]
    return Rule(**spec),l
def fit(grid,X,s,l,budget,seed,iid=False):
    ids=grid.labels(X).astype(np.int32)
    p=np.bincount(ids,minlength=grid.M)/len(ids)
    if not 0<=l<=1:raise ValueError('Invalid active weight')
    if budget<=0 or budget%s.g or (not iid and budget%len(ids)):raise ValueError('Use whole groups and whole balanced passes')
    if l==0:return p
    bg=group_input(ids,budget,seed+155819,iid)
    return blend(p,np.bincount(run(grid,s,bg.reshape(-1,s.g),seed+1390259).ravel(),minlength=grid.M)/budget,l)
def design(X,bits,key,iid):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not len(X) or X.shape[1]<2 or type(bits)!=int or bits<1 or X.shape[1]*bits>20:raise ValueError('Use 2 to 20 address bits on two or more coordinates')
    grid=Grid(X.shape[1],bits);s,l=fitted(len(X),key,iid)
    return X,grid,s,l
def estimate(X,bits=3,key='coh4',budget=65536,seed=77403,iid=False):
    X,grid,s,l=design(X,bits,key,iid)
    return grid,fit(grid,X,s,l,budget,seed,iid)
def programs(X,bits=3,key='coh4',budget=65536,seed=77403,iid=False,merge=True):
    """Yield (group of packed labels, active weight, OpenQASM source) per shot."""
    from alt_gate.build import circuit,draw_masks
    X,grid,s,l=design(X,bits,key,iid)
    if s.mode not in tuple(modes):raise ValueError('Select a circuit')
    if budget<=0 or budget%s.g or (not iid and budget%len(X)):raise ValueError('Use whole groups and whole balanced passes')
    v=group_input(grid.labels(X),budget,seed+155819,iid)
    rng=np.random.default_rng(seed+1390259)
    for w in v.reshape(-1,s.g):
        channel=s.mode.split('_')[0] if s.mode.startswith(('mid','cut','deph')) else 'coherent'
        masks=draw_masks(s.g,grid.m,channel,rng,bits=grid.bits)
        rows=list(map(int,w))
        yield rows,l,circuit(rows,grid.bits,grid.m,s.a,s.u,s.c,s.phi(),masks,merge and channel!='deph')
