"""Spectral Droplet estimators. All parameters are fixed before measuring."""
import numpy as np
from dataclasses import dataclass
import many
from collections import defaultdict

def length(d):return 1+d//2

def schedule(n,a,b):
    """n partial swaps with n-1 phase gates. Final CD phase is unobserved."""
    return [('S',float(a)) if j%2==0 else ('Z',float(b)) for j in range(2*n-1)]

def check(q):
    if np.min(q)<-2e-10 or np.max(abs(q.sum(axis=-1)-1))>2e-9:raise ArithmeticError('invalid probability')
    y=np.maximum(0.,q);return y/y.sum(-1,keepdims=True)

def sectors(lam,seq,diagnostics=False):
    # y=sin(theta)*h avoids division near lambda=1, with cos(theta)=lambda.
    x=np.ones_like(lam,complex);h=np.zeros_like(x);dev=0.
    for axis,v in seq:
        if axis=='S':
            c=np.cos(v);s=-1j*np.sin(v)
            x,h=(c+s*lam)*x+s*(1-lam**2)*h,s*x+(c-s*lam)*h
        elif axis=='Z':
            x=x*np.exp(-1j*v);h=h*np.exp(1j*v)
        else:raise ValueError(axis)
        if diagnostics:dev=max(dev,float(abs(abs(x)**2+(1-lam**2)*abs(h)**2-1.).max()))
    return x,h,dev

def words(seq,record):
    # Classical Markov chain on the integer angles n*arccos(lambda).
    mass={0:1.}
    for axis,a in seq:
        dest=defaultdict(float)
        if record=='all':w=.5
        elif record=='mix':w=float(np.sin(a)**2)
        else:raise ValueError(record)
        for n,v in mass.items():
            dest[n]+=(1-w)*v;dest[int(axis=='S')-n]+=w*v
        mass=dest
    out=np.zeros(1+sum(ax=='S' for ax,_ in seq))
    for j,v in mass.items():out[abs(j)]+=v
    return out

class Spectrum:
    def __init__(self,p,k):
        self.p=np.asarray(p,float);self.k=k
        self.X=np.sqrt(self.p.reshape(-1,1<<k).T)
        self.rho=self.X@self.X.T
        self.lam,self.U=np.linalg.eigh(self.rho)
        self.lam=np.clip(self.lam,0.,1.)
        self.K=self.U.T@self.X
        self.diag=np.diag(self.rho)
        self.M=np.outer(self.diag,(self.X*self.X).sum(0)).T.ravel()
    def F(self,z):
        return (self.U*z[...,None,:])@self.K
    def unpack(self,Y):
        return check(Y.swapaxes(-1,-2).reshape(Y.shape[:-2]+(len(self.p),)))
    def phase(self,t):
        e=np.exp(-1j*np.asarray(t)[...,None]*self.lam)
        return self.unpack(abs(self.F(e))**2)
    def strict_record(self,t,w=.5):
        return (1-w)**2*self.p+2*w*(1-w)*self.M+w*w*self.phase(t)
    def read(self,x,h):
        # Project onto and perpendicular to the original environment, keep both.
        A=self.F(x);B=self.F(self.lam*h)
        v=abs(h)**2@(self.K*self.K)
        return self.unpack(abs(A)**2-abs(B)**2+self.diag[:,None]*v[...,None,:])
    def walk(self,seq):
        x,h,_=sectors(self.lam,seq)
        return self.read(x,h)
    def table(self,n):
        z=self.lam;h=np.zeros_like(z);x=np.ones_like(z);out=[]
        for _ in range(n+1):
            out.append(self.read(x,h));x,h=z*x+(1-z*z)*h,x-z*h
            h=-h
        return np.array(out)
    def deph(self,seq,record='mix'):
        if record=='return':return return_channel(self,seq)
        probs=words(seq,record)
        return check(probs@self.table(len(probs)-1))
    def phase2(self,eta):
        Y=self.rho@self.X
        q=np.maximum(0.,self.p+eta*(Y*Y-self.X*(self.rho@Y)).T.ravel())
        return q/q.sum()
    def schmidt_deph(self):
        return self.unpack((self.U**2)@(self.K**2))

def direct(p,k,seq):
    """Classical walk without eigendecomposition in the original basis."""
    X=np.sqrt(p.reshape(-1,1<<k).T);rho=X@X.T
    a=X;b=np.zeros_like(a)
    # state = W(a) + S W(b) where W appends the second preparation.
    for axis,t in seq:
        c=np.cos(t);s=-1j*np.sin(t)
        if axis=='S':a,b=c*a+s*b,s*a+c*b
        elif axis=='Z':a,b=(c+s)*a+2*s*(rho@b),(c-s)*b
        else:raise ValueError(axis)
    y=abs(a)**2+2*(a.conj()*(rho@b)).real+np.outer(np.diag(rho),np.sum(abs(b)**2,axis=0))
    return check(y.T.ravel())

@dataclass
class Fit(many.Fit):
    def spectrum(self):return Spectrum(self.p,self.k)
    def law(self,seq,record='none'):
        return direct(self.p,self.k,seq) if record=='none' else self.spectrum().deph(seq,record)
    def program(self,seq,record='none'):
        import spin_gate
        return spin_gate.compile_qasm(self.p,self.k,seq,record)
    def phase(self,t):return self.spectrum().phase(t)
    def phase_program(self,t,mode='coherent',w=.5):
        import strict_gate
        return strict_gate.compile_qasm(self.p,self.k,t,mode,w)
def fit(data,bits):
    f=many.fit(data,bits)
    return Fit(f.g,f.p)

def return_channel(R,seq):
    """Record the CD return subspace at each Z. S pulses are unchanged."""
    l=R.lam;z=1-l*l
    A=np.ones((len(l),len(l)),complex);B=np.zeros_like(A)
    # S pulses between Z records combine. At final readout cross terms vanish.
    accum=0.
    for axis,t in list(seq)+[('Z',0.)]:
        if axis=='S':accum+=t;continue
        if axis!='Z':raise ValueError(axis)
        s=np.sin(accum);a=np.cos(accum)-1j*s*l;D=np.outer(a,a.conj())
        A,B=D*A+(s*s)*np.outer(z,z)*B,D.conj()*B+(s*s)*A
        accum=0.
    J=A.real-np.outer(l,l)*B.real
    v=np.diag(B.real)@(R.K**2)
    W=R.U[:,None,:]*R.K.T[None,:,:]
    y=np.einsum('ij,ij->i',W.reshape(-1,len(l))@J,W.reshape(-1,len(l))).reshape(R.X.shape)
    return R.unpack(y+R.diag[:,None]*v)

def small(p,k,n,a,b):
    """Analytical classical truncation through second order in the swap angle."""
    X=np.sqrt(p.reshape(-1,1<<k).T)
    r=X@X.T;y=r@X;H=(y*y-X*(r@y)).T.ravel()
    W=abs(np.exp(2j*b*np.arange(n)).sum())**2
    q=np.maximum(p+a*a*(W*(many.product(p,k)-p)+(n*n-W)*H),0.)
    return q/q.sum()
