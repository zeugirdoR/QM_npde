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
    def phi(self):return np.pi/2 if self.mode=='half' else np.pi
modes=['pi','half','mid','deph','pair','perm','walk']
@lru_cache(None)
def core():
    f=ct.CDLL(str(Path(__file__).with_name('group.so').resolve()))
    i,x,p,h=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.group.argtypes=[i,i,i,x,x,i,i,p,p,h,p,p];f.group.restype=None
    return f
def ptr(x):return x.ctypes.data
def run(grid,rule,X,seed=52,forced=None):
    g=rule.g;mode=modes.index(rule.mode)
    X=np.ascontiguousarray(X,np.int32)
    if not 2<=g<=10 or grid.m>20 or grid.bits<1 or grid.d<2 or X.ndim!=2 or X.shape[1]!=g or X.size<1 or not(0<=X.min()<=X.max()<grid.M):raise ValueError('Check group sizes, input labels and grid')
    if not np.isfinite([rule.a,rule.u]).all() or min(rule.a,rule.u)<0 or (mode>=4 and rule.a>1):raise ValueError('Invalid pulse or probability')
    out=np.empty_like(X)
    if forced is not None:
        forced=np.ascontiguousarray(forced,np.int32);mass=np.empty(len(X))
        if forced.shape!=X.shape or mode>=4 or not(0<=forced.min()<=forced.max()<grid.M):raise ValueError('Invalid forced schedule')
    core().group(grid.m,grid.bits,g,rule.a,rule.u,mode,len(X),ptr(X),ptr(out),int(seed),None if forced is None else ptr(forced),None if forced is None else ptr(mass))
    if forced is not None:return mass
    if out[0,0]<0:raise ArithmeticError('Zero-probability branch in floating point')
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
    base='grp_iid' if iid else 'grp_balanced'
    db=json.loads(Path(__file__).with_name(base+'_cal.json').read_text())['policy']
    key=min(map(int,db),key=lambda j:abs(np.log(j/n)))
    return db[str(key)]
def fitted(n,key,iid=False):
    spec,l=policy(n,iid)[key]
    return Rule(**spec),l
def fit(grid,X,s,l,budget,seed,iid=False):
    ids=grid.labels(X).astype(np.int32)
    p=np.bincount(ids,minlength=grid.M)/len(ids)
    if budget<=0 or budget%s.g or (not iid and budget%len(ids)):raise ValueError('Use whole groups and whole balanced passes')
    if l==0:return p
    bg=group_input(ids,budget,seed+155819,iid)
    return blend(p,np.bincount(run(grid,s,bg.reshape(-1,s.g),seed+1390259).ravel(),minlength=grid.M)/budget,l)
def design(X,bits,key,iid):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not len(X) or X.shape[1]<2 or type(bits)!=int or bits<1 or X.shape[1]*bits>20:raise ValueError('Use 2 to 20 address bits on two or more coordinates')
    grid=Grid(X.shape[1],bits);s,l=fitted(len(X),key,iid)
    return X,grid,s,l
def estimate(X,bits=3,key='coh8',budget=65536,seed=77403,iid=False):
    X,grid,s,l=design(X,bits,key,iid)
    return grid,fit(grid,X,s,l,budget,seed,iid)
def programs(X,bits=3,key='coh8',budget=65536,seed=77403,iid=False,merge=True):
    """Yield (group of packed labels, active weight, OpenQASM source) per shot."""
    from group_gate.build import circuit,draw_masks
    X,grid,s,l=design(X,bits,key,iid)
    if s.mode not in ('pi','half','mid','deph'):raise ValueError('Select a circuit')
    if budget<=0 or budget%s.g or (not iid and budget%len(X)):raise ValueError('Use whole groups and whole balanced passes')
    v=group_input(grid.labels(X),budget,seed+155819,iid)
    rng=np.random.default_rng(seed+1390259)
    for w in v.reshape(-1,s.g):
        channel=s.mode if s.mode in ('mid','deph') else 'coherent'
        masks=draw_masks(s.g,grid.m,channel,rng)
        rows=list(map(int,w))
        yield rows,l,circuit(rows,grid.bits,grid.m,s.a,s.u,s.phi(),masks,merge and channel!='deph')
def conditional_cells(grid,groups,rule,labels):
    """Expected active masses at the requested packed labels, averaged over input groups.
    This polynomial reference implementation is deliberately separate from the fast simulator.
    """
    from grprank_transfer import RowTransfer
    groups=np.asarray(groups,dtype=np.int64);z=np.asarray(labels,dtype=np.int64)
    if (rule.mode not in ('pi','half') or groups.ndim!=2 or groups.shape[1]!=rule.g
        or len(groups)==0 or z.ndim!=1 or np.any(groups<0) or np.any(groups>=grid.M)
        or np.any(z<0) or np.any(z>=grid.M)):raise ValueError('Check coherent rule, groups and packed query labels')
    out=np.zeros(len(z))
    for rows in groups:
        op=RowTransfer(list(map(int,rows)),grid.m,grid.bits,rule.a,rule.u,rule.phi())
        out+=np.array([op.pooled(int(i)) for i in z])
    return out/len(groups)
def conditional_query(X,points,bits=3,key='coh8',budget=65536,seed=77403,iid=False):
    X,grid,s,l=design(X,bits,key,iid)
    if budget<=0 or budget%s.g or (not iid and budget%len(X)):raise ValueError('Use whole groups and whole balanced passes')
    ids=grid.labels(X)
    labels,inv=np.unique(grid.labels(np.asarray(points,dtype=float)),return_inverse=True)
    groups=group_input(ids,budget,seed+155819,iid).reshape(-1,s.g)
    empirical=np.mean(ids[:,None]==labels,axis=0)
    return grid.M*blend(empirical,conditional_cells(grid,groups,s,labels),l)[inv]
