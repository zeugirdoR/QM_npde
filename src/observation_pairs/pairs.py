"""Two-row Droplet dynamics and classical controls. Run bash build.sh first."""
import ctypes as ct, numpy as np, json
from pathlib import Path
from functools import lru_cache
from roots import Grid
from dataclasses import dataclass,asdict
MODES=['quantum','mid','deph','cross','marg','coord']
@dataclass(frozen=True)
class Spec:
    mode:str='quantum'
    a:float=.55
    u:float=0.
    depth:int=1  # 0 denotes m sweeps
    phase:int=2  # multiples of pi/2
    def params(self):return asdict(self)
@lru_cache(None)
def lib():
    f=ct.CDLL(str(Path(__file__).with_name('libpair.so').resolve()))
    P,I,Z,F,H=ct.c_void_p,ct.c_int,ct.c_uint64,ct.c_double,ct.c_longlong
    for name,args,result in [('make',[I]*5+[F,F],P),('exact',[P,P,P,I,I],None),('discard',[P],None),('conditional',[P,I,I,P],None),('sample',[P,P,P,P,I,Z],None),('stats',[P,I],H)]:
        a=getattr(f,name);a.argtypes=args;a.restype=result
    return f
def addr(x):return x.ctypes.data
def score(q,w):return np.sqrt(np.maximum(0,1.-np.sum(np.sqrt(np.maximum(0,q))*w,axis=-1)))
def dist(p,q):return np.linalg.norm(np.sqrt(p.clip(min=0))-np.sqrt(q.clip(min=0)),axis=-1)/np.sqrt(2.)
def blend(P,Q,l):return (1.-l)*P+l*Q
class Law:
    def __init__(self,g,s):
        self.g=g;self.s=s;self.L=s.depth or g.m
        if not (1<=g.m<=12 and 1<=g.bits<=g.m and self.L>=1 and s.phase in (1,2) and s.u>=0 and np.isfinite([s.a,s.u]).all()):raise ValueError('Tested for 1 through 12 logical bits per row')
        if s.mode in ('cross','coord') and not 0<=s.a<=1:raise ValueError('Invalid swap rate')
        if s.mode=='marg' and self.L!=1:raise ValueError('One-sweep matched marginal control only')
        self.f=lib();self.ptr=self.f.make(g.m,g.bits,self.L,MODES.index(s.mode),s.phase,s.a,s.u)
    def __del__(self):
        if hasattr(self,'ptr'):self.f.discard(self.ptr)
    def stats(self):return (self.f.stats(self.ptr,0),self.f.stats(self.ptr,1))
    def exact(self,p,sym=False):
        if self.g.m>9:raise ValueError('Exact all-pairs expansion capped at nine bits per row')
        v=np.ascontiguousarray(np.atleast_2d(p).T,dtype=float)
        if len(v)!=self.g.M or np.min(v)<-1e-12 or not np.allclose(v.sum(0),1.,rtol=0.,atol=1e-9):raise ValueError('Use normalized input distributions.')
        out=np.zeros_like(v)
        self.f.exact(self.ptr,addr(v),addr(out),v.shape[1],int(sym))
        assert abs(out.sum(0)-1).max()<1.e-9 and out.min()>-1.e-12
        return out.T if np.ndim(p)==2 else out[:,0]
    def conditional(self,x,xp):
        assert 0<=x<self.g.M and 0<=xp<self.g.M
        q=np.zeros(self.g.M);self.f.conditional(self.ptr,int(x),int(xp),addr(q))
        assert q.min()>-1e-12 and abs(sum(q)-1.)<1.e-10
        return q
    def sample(self,x,xp,seed):
        x=np.ascontiguousarray(x,dtype=np.int32);xp=np.ascontiguousarray(xp,dtype=np.int32)
        if x.ndim!=1 or x.shape!=xp.shape or min(x.min(),xp.min())<0 or max(x.max(),xp.max())>=self.g.M:raise ValueError('Invalid paired labels')
        y=np.empty_like(x)
        self.f.sample(self.ptr,addr(x),addr(xp),addr(y),len(x),int(seed))
        return y
@lru_cache(None)
def policy(n):
    db=json.loads(Path(__file__).with_name('pair_policy.json').read_text())
    return db[str(min(map(int,db),key=lambda k:abs(np.log(k/n))))]
def config(n,key):
    s,l=policy(n)[key];return Spec(**s),l
def batch(ids,S,rng):
    ix=rng.integers(len(ids),size=(2,S))
    return ids[ix[0]],ids[ix[1]]
def estimate(X,bits=2,key='echo',shots=65536,seed=8732,prepared=None,outcome_seed=None):
    X=np.asarray(X,dtype=float);g=Grid(X.shape[1],bits);ids=g.labels(X).astype(np.int32)
    p=np.bincount(ids,minlength=g.M)/len(ids);s,l=config(len(ids),key)
    op=prepared if prepared is not None else Law(g,s)
    assert op.g==g and op.s==s
    if shots is None:q=op.exact(p)
    else:
        rng=np.random.default_rng(seed)
        x,y=batch(ids,shots,rng);z=op.sample(x,y,rng.integers(1<<62) if outcome_seed is None else outcome_seed);q=np.bincount(z,minlength=g.M)/shots
    return g,blend(p,q,l)

def shot_program(X,bits,rng,key='echo',low_budget=False):
    """Return the two input addresses, active branch weight, and one program to run."""
    from pair_gate.build import row_label,circuit
    X=np.asarray(X)
    if X.ndim!=2 or len(X)==0:raise ValueError('Need a nonempty input matrix')
    n=len(X)
    if low_budget:
        rules=json.loads(Path(__file__).with_name('pair_budget_policy.json').read_text())
        cfg,l=rules[str(min(map(int,rules),key=lambda k:abs(np.log(k/n))))][key];s=Spec(**cfg)
    else:s,l=config(n,key)
    if s.mode not in ('quantum','mid','deph'):raise ValueError('Choose a circuit setting')
    x,y=(row_label(X[int(i)].tolist(),bits) for i in rng.integers(n,size=2))
    m=bits*X.shape[1];L=s.depth or m
    masks=None if s.mode=='quantum' else [int(v) for v in rng.integers(1<<m,size=L)]
    edges=None if s.mode!='deph' else [int(v) for v in rng.integers(1<<m,size=L-1)]
    return x,y,l,circuit(x,y,m,bits,s.a,s.u,L,masks,True,edges,s.phase*np.pi/2)
