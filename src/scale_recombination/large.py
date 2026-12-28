"""Large-grid benchmark using direct evolution in the pair space, with independent checks."""
import numpy as np,ctypes,sys,json,time
from scipy.fft import fftn,ifftn
from pathlib import Path
import truth,routed,fast_control,protected as e
from roots import Grid
def setup():
    routed.lib=routed.build()
    P=ctypes.c_void_p;I=ctypes.c_int
    k=routed.lib.evolve_protected
    k.argtypes=[I,P,I,P,P,P,P];k.restype=None
def position(g,s,mode='wide',strength=1.):
    D=g.M;shape=(g.B,)*g.d
    v=np.ascontiguousarray(ifftn(s.reshape(shape),norm='ortho').ravel(),complex)
    seq=list(e.schedule(D,mode,strength));T=np.empty((D,D),complex)
    p=np.ascontiguousarray([a for a,b,c in seq],np.int32)
    t=np.array([b for a,b,c in seq],float)
    r=np.ascontiguousarray([c for a,b,c in seq],np.uint8)
    routed.lib.evolve_protected(D,v.ctypes.data,len(seq),p.ctypes.data,t.ctypes.data,r.ctypes.data,T.ctypes.data)
    return np.ascontiguousarray(fftn(T.reshape(shape+shape),norm='ortho',overwrite_x=True).reshape(D,D))
def route(T,s):
    d=routed.routevec(s);u=T@d
    for i in range(0,len(s),96):
        rows=slice(i,i+96)
        T[rows]-=2*u[rows,None]*d[None,:]
    return T
