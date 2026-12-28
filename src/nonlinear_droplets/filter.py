"""Spectral interference filter. Arrays use address zero for the DC mode."""
from math import pi,sqrt,log,log2,ceil,asin,sin
import numpy as np
from scipy.fft import fftn,ifftn
from roots import validation_loss
def scale(g,n):return 1<<max(1,round(log2(2*sqrt(n/log(g.M)))))
def gain(p,R):
    if not isinstance(R,(int,np.integer)) or R<1 or (R&(R-1)):
        raise ValueError('R must be a power of two')
    p=np.clip(np.asarray(p,float),0.,1.)
    # cos² products avoid dividing by a small sine.
    r=np.ones_like(p);a=1.-p
    for _ in range(int(R).bit_length()-1):
        r*=a
        a=(2*a-1)**2
    return np.clip(1.-r,0.,1.)
def spectrum(g,n):
    return fftn(np.sqrt(n/n.sum()).reshape((g.B,)*g.d),norm='ortho')
def state(c,R,kind='fejer'):
    p=abs(c)**2
    if kind=='fejer':w=gain(p,R)
    elif kind=='wiener':w=p/(p+3./(R*R))
    elif kind=='hard':w=(p>3./(R*R)).astype(float)
    else:raise ValueError(kind)
    w.flat[0]=1.
    z=c*w
    v=ifftn(z,norm='ortho').ravel()
    assert np.max(abs(v.imag))<1.e-11
    return v.real
def law(v,T=9):
    s=float(v@v)
    if not (0<s<1.+1e-10):raise ArithmeticError(s)
    a=v*v/s
    if T is None:return a
    e=max(0.,1.-s)**T
    return a*(1.-e)+e/len(a)
def selected(g,X,kind):
    tr,va,n=g.split(X);c=spectrum(g,tr)
    R0=scale(g,tr.sum())
    sizes=sorted({1,2,4,8,16,R0//2,R0,R0*2,R0*4,R0*8}-{0})
    def score(R):return validation_loss(law(state(c,R,kind),9 if kind=='fejer' else None),va)
    best=min(sizes,key=score)
    return law(state(spectrum(g,n),best,kind),9 if kind=='fejer' else None),int(best)
def calibration(s):
    if not 0<s<=1+1e-11:raise ValueError(s)
    if s>=1:return 0,1.
    j=max(1,ceil(pi/(4*asin(sqrt(s)))-.5))
    return j,min(1.,sin(pi/(4*j+2))/sqrt(s))
