"""Independent pair-momentum simulator retaining both species and all amplitudes."""
from math import sqrt,cos,sin,pi
import numpy as np
from scipy.fft import fftn,ifftn
from functools import lru_cache

@lru_cache(maxsize=16)
def pairs(g):
    # d-digit mixed-radix subtraction, no carry
    M=g.M;p=np.arange(1,M);K=p[:,None]
    x=sum(((((K//g.B**i)%g.B-(p//g.B**i)%g.B)%g.B)*g.B**i) for i in range(g.d))
    u,v=np.where(x)
    return p[v].reshape(M-1,M-2),x[u,v].reshape(M-1,M-2)

def evolve(C,g,mask,layers):
    keep=mask.ravel();lo=np.flatnonzero(keep);hi=np.flatnonzero(~keep)
    a,b=pairs(g);D=C.copy()
    for op,angle in layers:
        c,s=cos(angle),sin(angle)
        if op=='E':
            i=np.ix_(hi,lo);j=np.ix_(lo,hi)
            x=D[i];y=D[j].T
            D[i]=c*x-s*y;D[j]=(s*x+c*y).T
        elif op=='S':
            R=D[a,b].sum(axis=1)/sqrt(g.M-2);B=D[0,1:].copy()
            D[0,1:]=c*B+s*R
            D[a,b]+=(((c-1)*R-s*B)/sqrt(g.M-2))[:,None]
        else:raise ValueError(op)
    return D
def run(g,n,keep,layers):
    sh=(g.B,)*g.d
    c=fftn(np.sqrt(n/n.sum()).reshape(sh),norm='ortho').ravel()
    C=evolve(np.outer(c,c),g,keep,layers)
    Y=ifftn(C.reshape(sh+sh),norm='ortho').reshape(C.shape)
    return np.sum(abs(Y)**2,axis=1),Y
