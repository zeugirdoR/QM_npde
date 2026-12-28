"""Two-population interference with one persistent memory per packet of signed density modes."""
from dataclasses import dataclass,asdict,replace
from math import pi
from functools import lru_cache
from pathlib import Path
from roots import Grid
import numpy as np, ctypes as ct, json, model, time, sys
MODES=['coh','cut','bridge','deph']
@dataclass(frozen=True)
class Rule:
    mode:str='coh'
    gamma:float=pi/4
    L:int=2
    tau:float=1.25
    compensate:bool=True
    gain:float=1.
    penalty:float=.5
    blend:float=1.
    width:int=4
    extended:bool=False
@lru_cache(None)
def native():
    f=ct.CDLL(str(Path(__file__).with_name('libtwin.so').resolve())).calc
    i,x,p,h=ct.c_int,ct.c_double,ct.c_void_p,ct.c_uint64
    f.argtypes=[i,x,i,i,i,i,p,p,h,p,p];f.restype=None
    return f
def run(x,y,gamma,L,mode='coh',shots=32,seed=87,full=False):
    x=np.ascontiguousarray(x,np.float64);y=np.ascontiguousarray(y,np.float64)
    if (x.ndim!=2 or x.shape!=y.shape or not (1<=x.shape[1]<=16) or len(x)==0 or not np.isfinite(x).all() or not np.isfinite(y).all() or not (np.isfinite(gamma) and 1<=L<=1024 and 0<=shots<2**31)):raise ValueError('Check angles, dimensions, shots and rounds')
    if mode in ('bridge','cut') and x.shape[1]>10:raise ValueError('Reference dephasing implementation supports up to ten memory bits')
    o=np.empty((2,*x.shape));d=np.empty((2,len(x),1<<x.shape[1])) if full else None
    native()(x.shape[1],gamma,L,MODES.index(mode),shots,len(x),x.ctypes.data,y.ctypes.data,int(seed),o.ctypes.data,d.ctypes.data if full else None)
    return (o,d) if full else o
def walsh(x):
    """Orthonormal transform on the last axis."""
    a=np.array(x,dtype=float,order='C',copy=True)
    d=a.shape[-1];step=1
    while step<d:
        z=a.reshape(-1,step*2);v=z[:,:step].copy();z[:,:step]+=z[:,step:];z[:,step:]=v-z[:,step:];step*=2
    return a/np.sqrt(d)
def align(y,gamma):
    """E on the one-excitation sector, acting only on B's drive vector."""
    z=y.copy();w=z.shape[1];c,s=np.cos(gamma),np.sin(gamma)
    for k in range(2):
        for j in range(k,w-1,2):
            # basis 01 means the excitation is on the second site
            z[:,j],z[:,j+1]=c*z[:,j]+s*z[:,j+1],-s*z[:,j]+c*z[:,j+1]
    return z
def encode(grid,X):
    n=len(X);h=n//2
    if n<16:raise ValueError('Use at least 16 observations for the split pilots')
    q=model.pilot(grid,X)[1]
    a,b,c=walsh(np.sqrt(np.stack([model.pilot(grid,X[:h])[1],model.pilot(grid,X[h:])[1],q])))
    a[0]=0;b[0]=0
    return 2*np.sqrt(h)*a,2*np.sqrt(n-h)*b,c,q
def pulses(src,s):
    a,b=src[:2]
    if s.tau<=0 or len(a)%s.width:raise ValueError('Use positive scale and a width dividing the number of cells')
    x=np.arctan(a/s.tau).reshape(-1,s.width);y=np.arctan(b/s.tau).reshape(-1,s.width)
    if s.compensate:y=align(y,s.gamma)
    if s.extended:x=x*s.L;y=y*s.L
    return x,y
def signal(src,s,shots,seed):
    x,y=pulses(src,s)
    if s.mode=='local':return np.sin(np.stack([x+y,x-y])*.5).reshape(2,-1)**2
    if s.mode=='linear':
        a,b=src[:2];return np.stack([a+b,a-b])**2/(4*s.tau**2)
    return run(x,y,s.gamma,s.L,s.mode,shots,seed).reshape(2,-1)
def output(src,gain):
    # Last axis is frequency, including the DC coefficient held at gain one.
    gain[...,0]=1.
    q=walsh(src[2]*gain)**2
    return q/q.sum(axis=-1,keepdims=True)
def decode(src,s,z):
    gain=np.clip(s.gain*(z[0]-s.penalty*z[1]),0.,1.)
    q=output(src,gain)
    return (1-s.blend)*src[3]+s.blend*q
@lru_cache(None)
def fitted(n,key='coh'):
    db=json.loads(Path(__file__).with_name('twin_cal.json').read_text())['policy']
    label=min(db,key=lambda j:abs(np.log(int(j)/n)))
    return Rule(**db[label][key])
def fit(grid,X,s,shots=32,seed=9287):
    src=encode(grid,X);return decode(src,s,signal(src,s,shots,seed))
def setup(X,bits,key):
    X=np.asarray(X,float)
    if X.ndim!=2 or type(bits)!=int or bits<1 or X.shape[1]<2 or not 2<=X.shape[1]*bits<=16:raise ValueError('Use 2 to 16 address bits on at least two unit-cube coordinates')
    return X,Grid(X.shape[1],bits),key if isinstance(key,Rule) else fitted(len(X),key)
def estimate(X,bits=3,key='coh',shots=32,seed=9287):
    X,grid,s=setup(X,bits,key)
    return grid,fit(grid,X,s,shots,seed)
def programs(X,bits=3,key='coh',shots=32,seed=9287,ports=True):
    """Program, shot count groups. Dephasing masks are chosen afresh per shot."""
    from twin_gate.build import circuit,draw_masks
    X,grid,s=setup(X,bits,key);x,y=pulses(encode(grid,X),s);rng=np.random.default_rng(seed)
    if s.mode not in MODES or shots<1:raise ValueError('Use a circuit rule and positive shot count')
    for k,(a,b) in enumerate(zip(x,y)):
        for sign in (1,-1):
            reps=shots if s.mode=='coh' else 1
            for _ in range(shots//reps):
                masks=draw_masks(s.width,s.L,s.mode,rng)
                yield k,sign,reps,circuit(a.tolist(),b.tolist(),s.gamma,s.L,sign,masks,ports)
def from_counts(X,counts,bits=3,key='coh'):
    """Use a histogram with axes [arm, packet, measured memory word], ports marginalized."""
    X,grid,s=setup(X,bits,key);counts=np.asarray(counts,float)
    if (counts.shape!=(2,grid.M//s.width,1<<s.width) or np.any(counts<0) or not np.isfinite(counts).all() or counts.sum(-1).min()<=0):raise ValueError('Missing or invalid counts')
    masks=(np.arange(1<<s.width)[:,None]>>np.arange(s.width))&1
    z=(counts@masks/counts.sum(-1,keepdims=True)).reshape(2,-1)
    return grid,decode(encode(grid,X),s,z)
def dephased_means(src,s):
    """Exact bit means of the fully dephased control in O(M L), no simulated shots."""
    x,y=pulses(src,s)
    r=np.sin(s.gamma)**2;z=np.ones_like(x)
    for j in range(s.L):
        for angle,order in [(x,(0,1)),(y,(1,0))]:
            z*=np.cos(angle/s.L)
            for k in order:
                left=z[:,k:-1:2];right=z[:,k+1::2]
                diff=r*(right-left);left+=diff;right-=diff
    p=((1.-z)*.5).ravel()
    return np.stack([p,p])
