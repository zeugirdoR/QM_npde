"""Finite-time noncommuting density learner. No knowledge of population laws."""
from math import sqrt,log,asin,cos,sin
from dataclasses import dataclass
import numpy as np
from scipy.fft import fftn,ifftn,dctn,idctn
from roots import Grid,fwht,validation_loss

# Signal strengths in multiples of the universal square-root coefficient scale.
# There are physical sub-bands above the first candidate stopping threshold.
THRESH=(16.,8.,4.,2.,1.5,1.15,.95,.78,.60,0.)
STOPS=(1.5,1.15,.95,.78,.60)
BASES=('fourier','cosine','walsh')
ALPHA=.01

def transform(g,x,basis,back=False):
    if basis=='walsh':return fwht(x)/sqrt(g.M)
    if basis=='fourier':f=ifftn if back else fftn
    elif basis=='cosine':f=idctn if back else dctn
    else:raise ValueError(basis)
    y=f(x.reshape((g.B,)*g.d),norm='ortho').ravel()
    return y.real if back else y

@dataclass
class Spectrum:
    g:Grid
    basis:str
    values:np.ndarray
    strength:np.ndarray
    def inv(self,v):return transform(self.g,v,self.basis,True)

def spectrum(g,n,basis):
    root=np.sqrt(n+ALPHA)
    c=transform(g,root,basis)
    z=abs(c)*(2/sqrt(log(g.M)))
    z[0]=-1
    return Spectrum(g,basis,c/sqrt(float(n.sum()+ALPHA*g.M)),z)

def direct_amp(sp,cut):
    # Classical exact closed form for a completed band. All surplus norm stays at DC.
    a=np.where(sp.strength>=cut,sp.values,0)
    a[0]=sqrt(max(0.,1.-float(np.vdot(a,a).real)))
    return sp.inv(a)

def uniform(g):return np.full(g.M,1/sqrt(g.M))

def select(g,tr,va,bases=BASES,stops=STOPS):
    # Scores include zero time, the full empirical fit and a shared threshold menu.
    best=(validation_loss(np.full(g.M,1/g.M),va),('uniform',float(100)))
    raw=tr+ALPHA
    val=validation_loss(raw/raw.sum(),va)
    if val<best[0]:best=(val,(bases[0],0.))
    for basis in bases:
        sp=spectrum(g,tr,basis)
        for stop in stops:
            y=direct_amp(sp,stop)
            loss=validation_loss(y*y,va)
            if loss<best[0]:best=(loss,(basis,stop))
    return best[1]

def fit(g,X,info=False):
    a,b,n=g.split(X)
    key=select(g,a,b)
    psi=uniform(g) if key[0]=='uniform' else direct_amp(spectrum(g,n,key[0]),key[1])
    return (psi*psi,key) if info else psi*psi

def pulses(sp,stop):
    """Each returned row is (rotation angle, real normalized direction, band label)."""
    left=np.inf
    rem=1.
    seq=[]
    for cut in THRESH:
        if cut<stop:break
        inside=(sp.strength>=cut)&(sp.strength<left)
        left=cut
        if not inside.any():continue
        s=np.where(inside,sp.values,0.)
        amp=float(np.linalg.norm(s))
        if amp<1.e-14:continue
        theta=asin(min(1.,amp/sqrt(rem)))
        seq.append((theta,sp.inv(s)/amp,cut))
        rem-=amp*amp
    return seq

def schedule(g,n,key):
    return [] if key[0]=='uniform' else pulses(spectrum(g,n,key[0]),key[1])

def propagate(g,seq,mode='ordered'):
    """Exponentiate each rank-two Hamiltonian in its own plane in cell space."""
    e=uniform(g); y=e.copy()
    if mode=='reverse': seq=seq[::-1]
    elif mode=='simultaneous' and seq:
        v=sum(theta*b for theta,b,z in seq)
        a=np.linalg.norm(v);seq=[(a,v/a,None)]
    for theta,v,z in seq:
        a=e@y;b=v@y
        y+=((cos(theta)-1)*a-sin(theta)*b)*e+(sin(theta)*a+(cos(theta)-1)*b)*v
    return y

def fit_evolve(g,X):
    tr,va,n=g.split(X)
    key=select(g,tr,va)
    seq=schedule(g,n,key)
    psi=propagate(g,seq)
    return psi*psi
