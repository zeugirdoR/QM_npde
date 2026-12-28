"""Full joint roots from observations. Fourier reduction of the deterministic and fixed-point circuits."""
import numpy as np
from scipy.fft import fftn,ifftn
from functools import lru_cache
from pathlib import Path
from math import sqrt,atan2,cos,sin,asin,pi,ceil
from roots import Grid,validation_loss
import ctypes as ct
_dll=None
if Path(__file__).with_name('rotations.so').is_file():
    _dll=ct.CDLL(str(Path(__file__).resolve().with_name('rotations.so')))
    _dll.stream.argtypes=[ct.c_longlong,ct.c_longlong,ct.c_void_p,ct.c_void_p]
    _dll.stream.restype=ct.c_double

def pulses(ids):
    seen={};N=len(ids)
    for i,x in enumerate(ids):
        c=seen.get(x,0);seen[x]=c+1;u=N-i
        yield int(x),atan2(sqrt(c+1),sqrt(u-1))-atan2(sqrt(c),sqrt(u))
def drive(ids,M):
    z=np.ascontiguousarray(ids,dtype=np.int64)
    if z.ndim!=1 or not z.size or z.min()<0 or z.max()>=M:raise ValueError('Nonempty valid cell stream needed.')
    v=np.zeros(M)
    if _dll is not None:r=_dll.stream(z.size,M,z.ctypes.data,v.ctypes.data)
    else:
        r=1.
        for x,t in pulses(z):
            a=cos(t);b=sin(t)
            r,v[x]=a*r-b*v[x],b*r+a*v[x]
    assert abs(r)<1.e-8 and abs(v@v-1)<1.e-8 and v.min()>=-1.e-11
    return v

def tau(g,N):return g.B**2*N**(-2/(g.d+4))/32.
def amplitudes(g,counts):
    return np.sqrt(counts/counts.sum()).reshape((g.B,)*g.d)
def gains(B,t):
    j=np.arange(B);return np.exp(-4*t*np.sin(np.pi*j/B)**2)
@lru_cache(maxsize=256)
def transfer(g,t):
    a=gains(g.B,t)
    return tensor(a,g.d)
def tensor(a,d):
    v=a.copy()
    for i in range(1,d):v=v[...,None]*a
    return v
def normp(x):
    y=x.ravel().clip(min=0);return y/y.sum()
def filtered(g,b,t):
    v=ifftn(fftn(b.reshape((g.B,)*g.d))*transfer(g,t)).real.ravel()
    p=min(1.,float(v@v))
    return normp(v*v),p

def exact_schedule(p):
    # Scale the first-axis success amplitude down for exact amplification.
    if p>=1.:return 0,1.
    j=max(1,ceil(pi/(4*asin(sqrt(p)))-.5))
    return j,min(1.,sin(pi/(4*j+2))/sqrt(p))

def packet(g,b,t):
    """Separate all flag components. No conditioning. Small-grid verification only."""
    b=b.reshape((g.B,)*g.d)
    y=fftn(b);a=gains(g.B,t);c=np.sqrt(np.maximum(0.,1-a*a))
    powers=np.zeros_like(b)
    for mask in range(1<<g.d):
        v=y.copy()
        for j in range(g.d):v*=(c if (mask>>j)&1 else a).reshape((g.B,)+(1,)*j)
        z=ifftn(v).real**2
        if mask==0:good=z.copy()
        powers+=z
    p=min(1.,float(good.sum()))
    assert abs(powers.sum()-1)<2.e-8
    return normp(good),p,np.maximum(powers-good,0).ravel()
def fixed(data,levels=2):
    clean,p,bad=data
    e=max(0.,1.-p);T=3**levels
    return normp((1.-e**T)*clean+e**(T-1)*bad)
def choose(g,X,mode='root'):
    train,val,alln=g.split(X)
    def score(n,t):
        src=n.reshape((g.B,)*g.d)/n.sum()
        if mode=='root':return filtered(g,np.sqrt(src),t)[0]
        return normp(ifftn(fftn(src)*transfer(g,t)).real)
    candidates=[0.,.015625,.03125,.0625,.125,.25,.5,1.,2.,4.,32.]
    best=min(candidates,key=lambda t:validation_loss(score(train,t),val))
    return score(alln,best),best
