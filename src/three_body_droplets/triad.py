"""Three-register connected Hellinger gradient. Explicit logical program and classical contraction."""
import numpy as np
import sectors as st
from roots import Grid
from itertools import combinations
def frames(d):
    yield (0,0,0),1.
    for a,b in combinations(range(3),2):
        for j in range(d):
            for r,t in [(2*j+1,2*j+2),(2*j+2,2*j+1)]:
                h=[0,0,0];h[a]=r;h[b]=t
                yield tuple(h),-1/(6*d)
def path(d,strength,tau,slices=1,order='symmetric'):
    if slices<1:raise ValueError('Use a positive number of slices')
    seq=[(a,h,strength*w*tau/slices) for h,w in frames(d) for a in range(3)]
    if order=='symmetric':
        half=[(a,h,.5*t) for a,h,t in seq[:-1]]
        seq=half+[seq[-1]]+half[::-1]
    elif order=='reverse':seq.reverse()
    elif order!='forward':raise ValueError('Unknown splitting')
    return seq*slices
def rotate(y,axis,p,q,u,v,t,delta):
    """Exact exp(t*(p q.T - q p.T) ⊗ (uu.T-δI) ⊗ (vv.T-δI)) on the small core."""
    X=np.moveaxis(y,axis,0)
    z=(p+1j*q)@X.reshape(len(p),-1);z=z.reshape(X.shape[1:])
    # 00, 01/10, 11 sectors of the two projectors.
    a=np.expm1(-1j*t*delta**2)
    b=np.expm1(1j*t*delta*(1-delta))
    c=np.expm1(-1j*t*(1-delta)**2)
    r=u@z;l=z@v
    dz=a*z+(b-a)*(u[:,None]*r+l[:,None]*v)+(c-2*b+a)*(r@v)*np.outer(u,v)
    X+=p[:,None,None]*dz.real+q[:,None,None]*dz.imag
def orth(g,s,b):
    w=st.direction(s,b);w-=s*(s@w);a=np.linalg.norm(w)
    return st.translations(g,w/a if a>1.e-13 else np.zeros_like(w)),st.translations(g,s),float(a if a>1.e-13 else 0.)
class Circuit:
    def __init__(self,g,s,b):
        self.g=g;self.s=s;self.b=b
        self.P,self.Q,self.strength=orth(g,s,b)
        self.delta=1./g.M
    def pulses(self,tau=.375,slices=1,order='symmetric'):
        if not self.strength or tau==0:return []
        out=[]
        for a,h,t in path(self.g.d,self.strength,tau,slices,order):
            j,k=[h[i] for i in range(3) if i!=a]
            out.append((a,self.P[h[a]],self.Q[h[a]],self.Q[j],self.Q[k],t))
        return out
    def build(self,tau=.375,slices=1,order='symmetric'):
        import tri_gates
        return tri_gates.build(self.g,self.s,self.pulses(tau,slices,order))
    def compress(self):
        if hasattr(self,'basis'):return self
        # Keep economy QR columns, including a completion in rank-deficient cases.
        self.basis=np.linalg.qr(np.vstack([self.Q,self.P]).T,mode='reduced')[0]
        self.p=self.P@self.basis;self.q=self.Q@self.basis
        return self
    def core(self,tau=.375,slices=1,order='symmetric'):
        self.compress()
        y=np.einsum('i,j,k->ijk',self.q[0],self.q[0],self.q[0])
        if self.strength and tau:
            for a,h,t in path(self.g.d,self.strength,tau,slices,order):
                j,k=[h[i] for i in range(3) if i!=a]
                rotate(y,a,self.p[h[a]],self.q[h[a]],self.q[j],self.q[k],t,self.delta)
        if abs(np.vdot(y,y)-1)>1.e-9:raise ArithmeticError('Loss of unitarity')
        return y
    def reduced(self,y):
        r=y.shape[0]
        return np.stack([v@v.T for v in (np.moveaxis(y,a,0).reshape(r,-1) for a in range(3))])
    def read(self,rho):
        prob=np.sum((self.basis@rho)*self.basis,axis=-1)
        if prob.min()<-1.e-10 or np.max(abs(prob.sum(-1)-1))>1.e-8:raise ArithmeticError('Invalid mass')
        q=prob.clip(min=0)
        return q/q.sum(axis=-1,keepdims=True)
    def law(self,tau=.375,slices=1,order='symmetric'):
        return self.read(self.reduced(self.core(tau,slices,order)).mean(0))
    def rates(self):
        c=(self.Q@self.s)**2-self.delta
        w=np.zeros(len(c))
        for h,t in frames(self.g.d):w[h[0]]+=t*c[h[1]]*c[h[2]]
        return self.strength*w
    def tangent(self):
        return (self.rates()*(self.Q@self.s))@self.P-(self.rates()*(self.P@self.s))@self.Q
    def gradient(self,tau=.375):
        return st.norm2(self.s+tau*self.tangent())
    def product(self,tau=.375,slices=1,refresh=False):
        # Replace both controls by fixed expectations, retaining each actor and ordering.
        self.compress();c=self.q@self.q[0];c=c*c-self.delta
        z=np.tile(self.q[0],(3,1))
        for a,h,t in path(self.g.d,self.strength,tau,slices):
            j,k=[h[i] for i in range(3) if i!=a]
            if refresh:
                t*=np.prod([(self.q[h[i]]@z[i])**2-self.delta for i in range(3) if i!=a])
            else:t*=c[j]*c[k]
            p=self.p[h[a]];q=self.q[h[a]];x=z[a]@p;y=z[a]@q
            r=-2*np.sin(.5*t)**2;w=np.sin(t)
            z[a]+=p*(r*x+w*y)+q*(r*y-w*x)
        return self.read(z.T@z/3.)
    def exact_local(self,tau=.375):
        from scipy.linalg import expm
        self.compress();M=self.p.T@(self.rates()[:,None]*self.q)
        return st.norm2(self.basis@(expm(tau*(M-M.T))@self.q[0]))
def learn(g,X):
    s,b,_,_=st.pilots(g,X)
    return Circuit(g,s,b/np.linalg.norm(b))
def fit(g,X,tau=.375,backend=None,ratio=32768,slices=1):
    C=learn(g,X)
    if backend is None:return C.law(tau,slices)
    shots=int(ratio*g.M)
    # The measurement callback returns the preassigned arm histogram from all shots.
    counts=np.asarray(backend(C.build(tau,slices),shots))
    if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=shots:
        raise ValueError('Include every requested shot exactly once')
    return counts/shots

def fit_pooled(g,X,backend,shots=4096,tau=.375,slices=1):
    """Each trial returns three final positions. Use all three addresses in the density."""
    C=learn(g,X);counts=np.asarray(backend(C.build(tau,slices),shots))
    if counts.shape!=(3,g.M) or counts.dtype.kind not in 'iu' or counts.min()<0 or np.any(counts.sum(1)!=shots):
        raise ValueError('Each of the three addresses must be counted on every trial')
    return counts.sum(0)/(3*shots)
