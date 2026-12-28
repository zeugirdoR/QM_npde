"""Training. Receives signed scalar observations only. No model amplitudes or target state."""
from dataclasses import dataclass
from math import pi, sqrt, sin, cos, atan, log2
import numpy as np
from scipy.special import gammaln
from roots import Grid,fwht

def gamma_ratio(x):
    return np.exp(gammaln(x+.5)-gammaln(x))

@dataclass
class Data:
    counts: np.ndarray
    def __post_init__(self):
        self.M=len(self.counts)
        self.m=self.M.bit_length()-1
        self.C=int(self.counts.max())
        self.k=max(1,self.C.bit_length())
        self.norm=sqrt(self.C+.5)
        self.A=float(self.counts.sum()+.5*self.M)
        self.scale=sqrt(self.M)*self.norm/float(gamma_ratio(self.A))
        # Only a function of the INTEGER count. This is not a loader of model amplitudes.
        self.symbols=np.unique(self.counts)
        self.angles=2*np.arccos(np.clip(gamma_ratio(self.symbols+.5)/self.norm,0,1))

def ordered(gates):
    return sorted(gates,key=lambda u:u[0])

def term(w):
    j=int(w).bit_length()-1
    return j,int(w)^(1<<j)

def room(budget,j):
    return max(0.,pi/4-.005-budget[j])

def append(gates,spent,j,s,theta):
    gates.append((j,s,float(theta)))
    spent[j]+=abs(theta)
    assert spent[j] < pi/4

def train(grid,X,backend,per_wire=4,log=None):
    """Noiseless derivative rule plus a held-out one-comparison pulse test.
    Model selection runs on a 75/25 split. Refit uses all original rows.
    'backend' receives integer counts and pulse instructions. Its only response
    is an estimate of one signed expectation. No final readout is needed to fit.
    """
    tr,va,alln=grid.split(X)
    train_d,valid_d,full_d=map(Data,(tr,va,alln))
    if hasattr(backend,'prepare'):
        for d in (train_d,valid_d,full_d):backend.prepare(d)
    # Select a small proposal list using parity correlations of the raw counts.
    ranks=np.argsort(-abs(fwht(tr)),kind='stable')
    shortlist=[term(w) for w in ranks if w!=0][:per_wire*grid.m]
    accepted=[]
    spent=np.zeros(grid.m)
    for j,s in shortlist:
        cap=room(spent,j)
        if cap<1.e-10:continue
        unit=ordered(accepted+[(j,s,pi/2)])
        slope=train_d.scale*backend(train_d,unit)
        t=float(np.clip(atan(slope),-cap,cap))
        if abs(t)<1.e-12:continue
        probe=ordered(accepted+[(j,s,pi/2+t/2)])
        score=backend(valid_d,probe)
        gain=2*sin(t/2)*valid_d.scale*score
        if log is not None:
            log.append(dict(j=j,mask=s,theta=t,active=ordered(accepted),raw_estimate=score,
                            proposal_slope=slope,gain_estimate=gain,accepted=gain>0))
        if gain>0:append(accepted,spent,j,s,t)
    fitted=[]
    spent[:]=0
    for j,s,_ in accepted:
        cap=room(spent,j)
        if cap<1.e-10:continue
        slope=full_d.scale*backend(full_d,ordered(fitted+[(j,s,pi/2)]))
        append(fitted,spent,j,s,float(np.clip(atan(slope),-cap,cap)))
    return ordered(fitted)

def commuting(a,b):
    j,s,_=a;k,z,_=b
    return ((s>>k)&1)==((z>>j)&1)

def sign_std(L):
    return np.tan(pi/L)*sqrt(1+2/L)

def decode(y,L):
    # The sine window kills the cyclic first-moment wraparound. Do not clip.
    # cos(pi/2) and cos(3*pi/2) are exactly zero. A roundoff sign
    # here would randomly break ties in the pulse keep/reject decision.
    if np.ndim(y)==0:
        return 0. if y in (L//4,3*L//4) else -np.cos(2*pi*y/L)/cos(pi/L)
    y=np.asarray(y)
    return np.where((y==L//4)|(y==3*L//4),0.,-np.cos(2*pi*y/L)/cos(pi/L))

def distribution(mu,L):
    # QPE eigenbranches are equally weighted. Their laws are mirrored.
    z=np.arange(L)
    phi=np.arccos(np.clip(-mu,-1.,1.))
    w=np.sqrt(2./L)*np.sin(pi*z/L)
    p=abs(np.fft.fft(w*np.exp(1j*phi*z)))**2/L
    return .5*(p+p[(-z)%L])
