"""Shared numerical helpers for the paired grid experiments."""
import ctypes,subprocess
from pathlib import Path
import numpy as np
import truth

def build():
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','dense.cpp','-o','joint.so'],check=True)
    lib=ctypes.CDLL(str(Path('joint.so').resolve()))
    P=ctypes.c_void_p;I=ctypes.c_int
    lib.evolve_dense.argtypes=[I,P,I,P,P,P];lib.evolve_dense.restype=None
    lib.decode.argtypes=[I,I,P,P];lib.decode.restype=None
    return lib

def routevec(s):
    d=s.copy();d[0]+=1 if d[0]>=0 else -1
    return d/np.linalg.norm(d)
def pilot(n):
    return (n+.5)/(n.sum()+.5*len(n))
def decode(g,T):
    assert T.flags.c_contiguous and T.dtype==np.complex128 and T.shape==(g.M,g.M)
    q=np.zeros(g.M);lib.decode(g.m,g.bits,T.ctypes.data,q.ctypes.data)
    assert abs(q.sum()-1)<1e-9
    return q/q.sum()
def reflect(T,v):
    u=T@v.conj()
    z=-2*u+2*v*np.vdot(v,u)
    for i in range(0,len(v),96):
        j=slice(i,i+96)
        T[j]+=z[j,None]*v[None,:]+v[j,None]*z[None,:]
def metrics(g,W,q,seed):
    assert q.min()>=-1.e-13 and abs(q.sum()-1)<1.e-9
    q=q.clip(min=0.);q/=q.sum()
    H=lambda v:truth.assess(v,W)['H']
    rng=np.random.default_rng(seed)
    return [H(q)]+[float(np.mean([H(rng.multinomial(T,q)/T) for k in range(6)])) for T in (16*g.M,128*g.M)]

