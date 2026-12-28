"""Cross-coordinate two-row model. Exact compact-grid operators and finite shots."""
from functools import lru_cache
from dataclasses import dataclass,replace,asdict
from pathlib import Path
import ctypes as ct,numpy as np,json
from roots import Grid
@dataclass(frozen=True)
class Spec:
    mode:str='cz'
    a:float=.65
    k:float=1.
    u:float=0.
    depth:int=2   # 0 means twice the bit count of one row
    def L(self,g):return self.depth or 2*g.m
@lru_cache(None)
def lib():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('libxc.so')))
    I,F,P,H=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    for name,args in [('process',[I]*3+[F]*3+[I,P,P,I,I]),('collapse',[I,I,P,P,P]),('lookup',[I,P,I,P,P,P,H]),('draws',[I]*3+[F]*3+[I,I,P,P,P,H])]:
        func=getattr(f,name);func.argtypes=args;func.restype=None
    return f
def ptr(x):return x.ctypes.data
def score(q,w):return np.sqrt(np.maximum(0.,1.-np.sum(np.sqrt(np.maximum(q,0))*w,axis=-1)))
def dist(q,r):return np.linalg.norm(np.sqrt(q.clip(min=0))-np.sqrt(r.clip(min=0)),axis=-1)/np.sqrt(2.)
def blend(p,q,l):return (1-l)*p+l*q
@lru_cache(None)
def sectors(g):
    m=g.m;d=g.d;b=g.bits
    assert 2<=m<=8
    labels=np.arange(g.M**2,dtype=np.int32)
    physical=np.zeros_like(labels)
    for j in range(m):
        t=(j%d)*b+j//d
        physical|=((labels>>(2*j))&1)<<t
        physical|=((labels>>(2*j+1))&1)<<(m+t)
    pop=np.array([x.bit_count() for x in range(g.M**2)])
    edges=pop[labels&(labels>>1)]
    return [(labels[pop==i],physical[pop==i],edges[pop==i]) for i in range(2*m+1)]
def validate(g,s):
    if not (2<=g.d and 1<=g.bits and g.m<=14 and s.depth>=0 and 0<=s.u and s.k>=0 and s.a>=0 and np.isfinite([s.k,s.a,s.u]).all()):raise ValueError('Invalid grid or settings')
    if s.mode in ['cross','coord','walk'] and (s.a>1 or s.k>1):raise ValueError('Invalid classical probability')
def apply(g,s,idx,X,inverse=False,stochastic=0):
    assert X.flags.c_contiguous and X.dtype==float and X.shape==(len(idx),len(idx))
    lib().process(g.m,g.bits,s.L(g),s.a,s.k,s.u,len(idx),ptr(idx),ptr(X),int(inverse),stochastic)
    return X
def collapse(g,physical,T,tail=False):
    # Summing the columns into the visible address table. Keep layout compact.
    n=len(T);q=np.zeros((n,g.M))
    assert T.shape==(n,n) and T.dtype==float and T.flags.c_contiguous
    ix=np.ascontiguousarray(physical//g.M if tail else physical%g.M,dtype=np.int32)
    # consume [output,input], collapse by output A, write in input order
    lib().collapse(n,g.M,ptr(ix),ptr(T),ptr(q))
    return q
def classic_table(g,s):
    D=g.M;x=np.arange(D**2);p=x%D;b=x//D
    ans=np.zeros((D**2,D))
    step=g.bits if s.mode=='coord' else 1
    masks=[(2**step-1)<<i for i in range(0,g.m,step)]
    rates=[s.a*2**(-s.u*(i%g.bits)) for i in range(0,g.m,step)]
    for z in range(1<<len(masks)):
        mask=sum(v for i,v in enumerate(masks) if (z>>i)&1)
        w=np.prod([v if (z>>i)&1 else 1-v for i,v in enumerate(rates)])
        ans[x,p^((p^b)&mask)]+=w
    return ans
def bank(g,s,modes=None,tail=False):
    validate(g,s);modes=set(modes or [s.mode]);D=g.M
    if g.m>7:raise ValueError('Use sampling for more than seven bits per observation')
    if modes<=set(['cross','coord']):return {k:classic_table(g,replace(s,mode=k)) for k in modes}
    out={k:np.empty((D*D,D)) for k in modes}
    for idx,physical,edge in sectors(g):
        n=len(idx)
        if modes & {'cz','cs','mid'}:
            v=apply(g,s,idx,np.eye(n))
            if 'mid' in modes:
                w=v*v
                out['mid'][physical]=w.T@collapse(g,physical,np.ascontiguousarray(w.T),tail)
            if 'cz' in modes:
                u=apply(g,s,idx,v*(1.-2*(edge[:,None]%2)),True)
                out['cz'][physical]=collapse(g,physical,u*u,tail)
            if 'cs' in modes:
                x=apply(g,s,idx,v*np.array([1.,0.,-1.,0.])[edge%4,None],True)
                y=apply(g,s,idx,v*np.array([0.,1.,0.,-1.])[edge%4,None],True)
                out['cs'][physical]=collapse(g,physical,x*x+y*y,tail)
        for name in modes & {'deph','walk'}:
            w=apply(g,s,idx,np.eye(n),False,1 if name=='deph' else 2)
            out[name][physical]=w.T@collapse(g,physical,np.ascontiguousarray(w.T),tail)
    for k,T in out.items():
        assert T.min()>-1e-11 and abs(T.sum(1)-1).max()<1e-10,k
        T.clip(0.,1.,out=T);T/=T.sum(1)[:,None]
    return out
def exact(P,T):
    p=np.atleast_2d(P);J=(p[:,:,None]*p[:,None,:]).reshape(len(p),-1)
    z=J@T
    return z if np.ndim(P)==2 else z[0]
def newdraw(ids,S,seed):
    keys=np.random.default_rng(seed).integers(len(ids),size=(S,2))
    return ids[keys[:,0]],ids[keys[:,1]]
def draw(g,s,X,Y,seed,cdf=None):
    validate(g,s)
    X=np.ascontiguousarray(X,np.int32);Y=np.ascontiguousarray(Y,np.int32);z=np.empty_like(X)
    assert X.shape==Y.shape and X.ndim==1 and min(X.min(),Y.min())>=0 and max(X.max(),Y.max())<g.M
    if cdf is None and s.mode in ("cz","cs"):return window(g,s,X,Y,seed)
    if s.mode.startswith("local"):
        r=np.ascontiguousarray(local_rates(g,s));windowlib().local(g.m,g.bits,ptr(r),len(X),ptr(X),ptr(Y),ptr(z),int(seed));return z
    if s.mode=="mid":
        if s.depth!=2 and cdf is None:raise ValueError("Deep midpoint needs the exact compact table")
        s=replace(s,mode="deph")
    if cdf is not None:
        assert cdf.shape==(g.M**2,g.M) and cdf.flags.c_contiguous and cdf.dtype==float
        lib().lookup(g.M,ptr(cdf),len(X),ptr(X),ptr(Y),ptr(z),int(seed))
    else:
        mode={'deph':0,'cross':1,'coord':2,'walk':3}[s.mode]
        lib().draws(g.m,g.bits,s.L(g),s.a,s.k,s.u,mode,len(X),ptr(X),ptr(Y),ptr(z),int(seed))
    return z
def cumulative(T):
    v=T.cumsum(1);v[:,-1]=1.;return v
def local_rates(g,s):
    j=np.arange(2*g.m-1);t=np.arange(s.L(g))[:,None]
    drive=np.sum(((t+j)%2==0)*(1.+.35*np.sin(t*(j+1))),axis=0)
    drive*=np.where(j%2,s.k,1.)*np.exp2(-s.u*(j//2//g.d))
    return np.sin(2*s.a*drive)**2*(1. if s.mode=='localz' else .5)
@lru_cache(None)
def controls(g):
    i=np.arange(g.M**2);bits=np.array([p+r*g.m for j in range(g.m) for p in [(j%g.d)*g.bits+j//g.d] for r in range(2)])
    z=np.pad((i[:,None]>>bits)&1,((0,0),(1,1)))
    out=[]
    for j in range(2*g.m-1):
        a=i[(z[:,j+1]==0)&(z[:,j+2]==1)&(z[:,j]!=z[:,j+3])]
        out.append((a,a^(1<<bits[j])^(1<<bits[j+1])))
    return out
def local_exact(P,g,s):
    p=np.atleast_2d(P);J=(p[:,:,None]*p[:,None,:]).reshape(len(p),-1).T.copy()
    a=J.copy();b=J.copy();steps=list(zip(controls(g),local_rates(g,s)))
    for target,direction in [(a,steps),(b,reversed(steps))]:
        for (x,y),r in direction:
            delta=r*(target[y]-target[x]);target[x]+=delta;target[y]-=delta
    ans=(.5*(a+b)).T.reshape(len(p),g.M,g.M).sum(1)
    return ans if np.ndim(P)==2 else ans[0]
@lru_cache(None)
def policy(n,budget=False):
    d=json.loads(Path(__file__).with_name('xc_policy.json').read_text())['small' if budget else 'ideal']
    return d[str(min(map(int,d),key=lambda k:abs(np.log(k/n))))]
def config(n,key,budget=False):
    s,l=policy(n,budget)[key];return Spec(**s),l
@lru_cache(None)
def windowlib():
    f=ct.CDLL(str(Path(__file__).resolve().with_name('window.so')))
    I,F,P,H=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.window.argtypes=[I,I,F,F,F,I,I,P,P,P,H,P,P];f.window.restype=None
    f.local.argtypes=[I,I,P,I,P,P,P,H];f.local.restype=None
    return f
def window(g,s,x,y,seed,forced=None):
    validate(g,s)
    assert s.depth==2 and s.mode in ('cz','cs')
    x=np.ascontiguousarray(x,np.int32);y=np.ascontiguousarray(y,np.int32)
    assert x.shape==y.shape and x.ndim==1 and min(x.min(),y.min())>=0 and max(x.max(),y.max())<g.M
    z=np.empty_like(x);mass=None
    if forced is not None:
        forced=np.ascontiguousarray(forced,np.int32);assert forced.shape==x.shape
        mass=np.empty(len(x))
    windowlib().window(g.m,g.bits,s.a,s.k,s.u,2 if s.mode=='cz' else 1,len(x),ptr(x),ptr(y),ptr(z),int(seed),None if forced is None else ptr(forced),None if mass is None else ptr(mass))
    return z%g.M if forced is None else mass
@lru_cache(None)
def refit_policy(n):
    db=json.loads(Path(__file__).with_name('xc_refit.json').read_text())['policy']
    return db[str(min(map(int,db),key=lambda k:abs(np.log(k/n))))]
def resolve(g,n,key='auto',policy_name='auto'):
    if policy_name=='auto':policy_name='fine' if g.m==12 else 'ideal'
    if key=='auto':key='echo' if policy_name=='fine' else 'net' if g.m<=7 else 'shallow'
    if policy_name=='fine':
        if g.m!=12:raise ValueError('Fine calibration is for exactly twelve bits per row')
        d,l=refit_policy(n)[key];return Spec(**d),l
    if policy_name not in ['ideal','small']:raise ValueError('Unknown calibration')
    return config(n,key,policy_name=='small')
def predict(g,X,s,l,shots,seed,read_seed,cdf=None):
    ids=g.labels(X).astype(np.int32);p=np.bincount(ids,minlength=g.M)/len(ids)
    if shots is None:
        if g.m>7:raise ValueError('Use the sampling interface above 7 bits')
        q=local_exact(p,g,s) if s.mode.startswith('local') else exact(p,bank(g,s)[s.mode])
    else:
        if not isinstance(shots,int) or shots<1:raise ValueError('Need a positive integer shot count')
        if cdf is None and (s.mode in ['cz','cs','mid']) and s.depth!=2:
            cdf=cumulative(bank(g,s)[s.mode])
        x,y=newdraw(ids,shots,seed)
        z=draw(g,s,x,y,read_seed,cdf)
        q=np.bincount(z,minlength=g.M)/shots
    return blend(p,q,l)
def estimate(X,bits=2,key='auto',shots=65536,seed=736951,policy_name='auto'):
    X=np.asarray(X,dtype=float)
    if X.ndim!=2 or not len(X) or X.shape[1]<2 or not isinstance(bits,int) or bits<1 or X.shape[1]*bits>14:raise ValueError('Use 2 to 14 bits per row with two or more coordinates')
    g=Grid(X.shape[1],bits);s,l=resolve(g,len(X),key,policy_name)
    return g,predict(g,X,s,l,shots,seed,seed+1890731)
def program(X,bits,rng,key='auto',policy_name='auto'):
    from xc_gate.build import row_label,circuit,draw_masks
    X=np.asarray(X);g=Grid(X.shape[1],bits);s,l=resolve(g,len(X),key,policy_name)
    if s.mode not in ['cz','cs','deph','mid']:raise ValueError('Select a physical circuit or a dephased version')
    x,xp=[row_label(X[i],bits) for i in rng.integers(len(X),size=2)]
    L=s.L(g);phi=np.pi/2 if s.mode=='cs' else np.pi
    masks=draw_masks(g.m,L,s.mode if s.mode in ['mid','deph'] else 'coherent',rng)
    return x,xp,l,circuit(x,xp,g.m,g.bits,s.a,s.u,L,s.k,phi,masks)
