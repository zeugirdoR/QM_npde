"""Scale-phase echo with analytic and held-out self-dual criteria.
Convolution cost O((r² + Kr)D log D) for r base factors and K policies.
"""
import numpy as np
from scipy.fft import fftn,ifftn
from functools import lru_cache
from itertools import combinations_with_replacement
from roots import Grid
import protected,router_gates as rg,overlap
from routed import pilot

@lru_cache(None)
def bands(g):
    k=np.arange(g.M);rho=np.zeros(g.M,int)
    for j in range(g.d):
        z=(k>>(g.bits*j))&(g.B-1)
        rho=np.maximum(rho,np.minimum(z,g.B-z))
    return np.searchsorted(np.r_[0,1<<np.arange(g.bits)],rho)
def moments(g,n):
    p=n/n.sum()
    return ifftn(p.reshape((g.B,)*g.d),norm='forward').ravel()
def powers(g,n):
    """Return number of signed modes, empirical energy, unbiased variance, signal estimate."""
    N=n.sum()
    if N<=1:raise ValueError('Need at least two observations.')
    j=bands(g);m=np.bincount(j)[1:];E=np.bincount(j,weights=abs(moments(g,n))**2)[1:]
    V=(m-E)/(N-1.)
    return m,E,V,E-V

def gains(g,n,alpha=.5):
    m,E,V,S=powers(g,n)
    a=n.sum()/(n.sum()+alpha*g.M)
    z=np.divide(S,a*E,out=np.zeros_like(S),where=E>0.)
    return np.r_[1.,np.clip(z,0.,1.)]
def theta(g,gain):
    return np.arccos(np.clip(np.asarray(gain)[bands(g)],0,1))
def policies(g,n):
    """Finite library fixed before inspecting truth. Last choice is plug-in."""
    return np.array([[1.,*k] for k in combinations_with_replacement([1.,.5,0.],g.bits)]+[gains(g,n).tolist()])
def state(g,s,angles,mode='AB',reflect=True,literal=True):
    """Independent D² reference for testing small instances and timing payloads."""
    shape=(g.B,)*g.d
    v=np.fft.ifftn(s.reshape(shape),norm='ortho').ravel()
    M=protected.echo(np.outer(v,v),mode,literal=literal)
    if reflect:M=overlap.reflect(M,v)
    assert abs(angles[0])<1.e-13
    p=np.exp(1j*angles)
    M[:,0]*=p;M[0,:]*=p
    W=np.fft.fftn(M.reshape(shape*2),norm='ortho').reshape(g.M,g.M)
    d=rg.router_vector(s)
    return W-2*np.outer(W@d,d)
def score(q,h):
    """Escort action with constant removed and divided by 4. h is a probability vector."""
    return 1.-np.sqrt(np.asarray(q))@np.sqrt(h)
def classical(g,n):
    """Equally informed estimates with ordinary FFTs and the same empirical gains."""
    weights=gains(g,n,0)[bands(g)]
    dims=(g.B,)*g.d
    f=fftn((moments(g,n)*weights).reshape(dims),norm='forward').real.ravel()
    f=f.clip(min=0.);f/=f.sum()
    w=gains(g,n)[bands(g)]
    s=np.sqrt(pilot(n))
    u=fftn((ifftn(s.reshape(dims),norm='ortho').ravel()*w).reshape(dims),norm='ortho').real.ravel()
    u=u*u;u/=u.sum()
    return f,u

class Engine:
    """Compute all phase policies without allocating the D-by-D joint state."""
    def __init__(self,g,s,mode='AB',reflect=True):
        self.g=g;D=g.M;shape=(g.B,)*g.d;self.dims=shape
        assert np.isrealobj(s) and abs(np.dot(s,s)-1)<1.e-9 and s.size==D
        v=ifftn(s.reshape(shape),norm='ortho').ravel()
        U,C,h=protected.factors(v,mode,1.,reflect)
        self.col=U@(C@U[0]);self.col[0]+=h[0]
        self.d=rg.router_vector(s)
        B=self.fft(U.T)/np.sqrt(D);A=C.T@B
        self.t=t=self.fft(h)/D
        wd=(B@self.d)@A+self.inv(self.fft(t)*self.fft(self.d).conj())
        self.A=A=np.vstack((A,-2*wd))
        self.B=B=np.vstack((B,self.d))
        self.u=u=np.ones(D)/np.sqrt(D);self.Ju=u-2*(self.d@u)*self.d
        part=self.inv((self.fft(A)*self.fft(B)).sum(axis=0))
        acc=np.zeros(D,complex)
        for j in range(len(A)):
            z=self.fft(A[:j+1]*A[j].conj())*self.fft(B[:j+1]*B[j].conj())
            acc+=2*z.sum(0)-z[-1]
        self.base=D*abs(t)**2+2*(t.conj()*part).real+self.inv(acc).real
        self.Bfilter=self.fft(B.conj()*self.Ju)
        self.Afilter=self.fft(A.conj()*u)
        self.fJu=self.fft(self.Ju)
        self.fJu2=self.fft(self.Ju**2)
    def fft(self,a):
        return fftn(a.reshape((-1,)+self.dims),axes=tuple(range(1,1+self.g.d))).reshape(a.shape)
    def inv(self,a):return ifftn(a.reshape(self.dims)).ravel()
    def evaluate(self,angles):
        # Phase insertion produces R*(Ju)^T+u*(JR)^T in the measured basis.
        assert abs(angles[0])<1.e-12
        if not np.any(angles):q=self.base.copy()
        else:
            R=self.fft((np.exp(1j*angles)-1)*self.col)/np.sqrt(self.g.M)
            S=R-2*(R@self.d)*self.d
            cross=(self.fft(self.A.conj()*R)*self.Bfilter + self.fft(self.B.conj()*S)*self.Afilter).sum(0)
            # <baseline, update> and both quadratic terms, grouped by a+b.
            cross+=self.fft(R*self.u)*self.fft(self.Ju*S.conj())
            quad=self.fft(abs(R)**2)*self.fJu2
            d0=self.inv(self.fft(R)*self.fJu)+self.u[0]*S.sum()
            q=self.base+2*(self.t.conj()*d0).real+self.inv(2*cross+quad).real+np.vdot(S,S).real/self.g.M
        if q.min()<-1.e-10 or abs(q.sum()-1)>1.e-9:raise ArithmeticError('invalid law')
        q=q.clip(min=0);return q/q.sum()
    def predict(self,gain):return self.evaluate(theta(self.g,gain))

def check():
    rng=np.random.default_rng(804531);err=[];n=0
    for g in (Grid(3,1),Grid(2,2),Grid(3,2),Grid(2,3),Grid(4,2)):
        for mode in ('base','AB','BA','weak','repeat'):
            for ref in (True,False):
                s=rng.random(g.M);s/=np.linalg.norm(s)
                engine=Engine(g,s,mode,ref)
                for th in (np.zeros(g.M),theta(g,np.r_[1.,rng.random(g.bits)]),np.r_[0.,rng.normal(size=g.M-1)]):
                    q=engine.evaluate(th);p=protected.fold(g,state(g,s,th,mode,ref))
                    err.append(max(abs(q-p)));n+=1
    print(n,'exact joint laws vs fast FFT, max probability error',max(err))
    assert max(err)<2e-11
if __name__=='__main__':check()
