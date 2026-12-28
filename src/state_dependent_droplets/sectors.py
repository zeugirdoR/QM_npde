"""Local translations give a Laplacian weight on every change of total momentum.
The interaction is learned from Hellinger loss and applied to both pilot registers.
"""
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfftn,irfftn
from scipy.linalg import expm
from roots import Grid
import model as m
EPS=m.EPS

def norm2(x):
    y=x*x
    return y/y.sum()

def pilots(g,X):
    """Same full-data estimator as before, plus four leave-one-block-out root estimates."""
    p,q,h=m.pilot(g,X)
    folds=np.array_split(X,4)
    a=np.stack([np.sqrt(m.pilot(g,np.concatenate(folds[:i]+folds[i+1:]))[1]) for i in range(4)])
    return np.sqrt(q),a.mean(0),np.sqrt(p),np.sqrt(h)

def direction(s,b):
    return (1.-EPS)*s*b/np.sqrt((1.-EPS)*s*s+EPS/s.size)

def score(q,b):return 1.-b@np.sqrt((1-EPS)*q+EPS/b.size)

def translations(g,a):
    y=a.reshape((g.B,)*g.d)
    return np.stack([a]+[np.roll(y,t,axis=g.d-1-j).ravel() for j in range(g.d) for t in (-1,1)])

@dataclass
class Flow:
    g:Grid
    p:np.ndarray
    q:np.ndarray
    r:np.ndarray
    c:np.ndarray

    def plan(self,tau=.25,reps=1,order='symmetric'):
        if not len(self.c) or tau==0:return []
        path=list(range(len(self.c)))
        if order=='symmetric':
            path=path[1:]+[0]+path[:0:-1]
        elif order=='reverse':path.reverse()
        elif order!='forward':raise ValueError('Unknown Trotter order')
        return [(i,float(tau*self.c[i]/reps*(.5 if order=='symmetric' and i else 1))) for i in path]*reps

    def planes(self,tau=.25,reps=1,order='symmetric'):
        return [(self.p[i],self.q[i],self.r[i],t) for i,t in self.plan(tau,reps,order)]

    def build(self,s):
        # State = s ⊗ s + sum_i [u_i p_i + w_i q_i] ⊗ r_i.
        n=len(self.c);self.s=s
        if not n:return self
        self.L=L=np.vstack([self.p,self.q])
        self.R=R=np.vstack([self.r,self.r])
        self.gram=(L@L.T)*(R@R.T)
        self.b0=(L@s)*(R@s)
        self.d=d=s.copy();d[0]+=1;d/=np.linalg.norm(d)
        self.Jr=self.r-2*(self.r@d)[:,None]*d
        return self

    def coeffs(self,tau=.25,reps=1,order='symmetric'):
        n=len(self.c);y=np.zeros(2*n)
        if not n:return y
        if order=='exact':
            A=np.zeros((2*n+1,2*n+1))
            terms=np.column_stack((self.gram,self.b0))
            A[:n]=self.c[:,None]*terms[n:]
            A[n:2*n]=-self.c[:,None]*terms[:n]
            return expm(tau*A)[:-1,-1]
        for i,t in self.plan(tau,reps,order):
            x=self.b0[i]+self.gram[i]@y;z=self.b0[n+i]+self.gram[n+i]@y
            a=-2*np.sin(t/2)**2;b=np.sin(t)
            y[i]+=a*x+b*z;y[n+i]+=a*z-b*x
        return y

    def tangent(self):
        n=len(self.c)
        if not n:return np.zeros_like(self.s)
        return ((self.r@self.s)**2*self.c*((self.q@self.s)))@self.p-((self.r@self.s)**2*self.c*(self.p@self.s))@self.q

    def factors(self,tau=.25,reps=1,order='symmetric'):
        n=len(self.c);e=np.zeros_like(self.s);e[0]=1.
        if not n:return -self.s[None],e[None]
        y=self.coeffs(tau,reps,order)
        V=y[:n,None]*self.p+y[n:,None]*self.q
        return np.vstack([-self.s,V]),np.vstack([e,self.Jr])

    def law(self,tau=.25,reps=1,order='symmetric'):
        if not len(self.c):return self.s*self.s
        return fold(self.g,*self.factors(tau,reps,order))

def learn(g,s,b,nonzero=False):
    """s is the direction-learning pilot and b the mean target root."""
    u=direction(s,b)
    v=s.copy()
    if nonzero:
        u-=u.mean();v-=v.mean()
    nv=np.linalg.norm(v)
    if nv>1.e-14:v/=nv
    u-=v*(v@u)
    nu=np.linalg.norm(u)
    if min(nv,nu)<1.e-13:
        E=np.empty((0,len(s)));return Flow(g,E,E,E,np.empty(0))
    p=translations(g,u/nu);q=translations(g,v)
    c=np.r_[1.,np.full(2*g.d,-1./(2*g.d))]*nu*nv**3
    return Flow(g,p,q,q,c)

def fold(g,A,B):
    """Exact law of x=a-b for T=A^T B. No D-by-D matrix."""
    sh=(g.B,)*g.d
    axes=tuple(range(1,g.d+1))
    def fft(z):return rfftn(z.reshape((-1,)+sh),axes=axes)
    i,j=np.triu_indices(len(A))
    ans=0.
    for k in range(0,len(i),24):
        row=i[k:k+24];col=j[k:k+24]
        z=fft(A[row]*A[col])*fft(B[row]*B[col]).conj()
        z[row!=col]*=2
        ans=ans+z.sum(0)
    y=irfftn(ans,s=sh).ravel()
    if abs(y.sum()-1)>1.e-9 or y.min()< -1.e-11:raise ArithmeticError('Nonphysical output law')
    y=y.clip(min=0);return y/y.sum()

def classical(g,X,kind='root',tau=.25):
    if kind=='root':return m.pilot(g,X)[1]
    s,b,_,_=pilots(g,X)
    if kind=='barycenter':return norm2(b)
    if kind=='blend':return norm2((1-tau)*s+tau*b)
    f=learn(g,s,b).build(s)
    if kind=='tangent':return norm2(s+tau*f.tangent())
    if kind=='column':
        A,B=f.factors(tau)
        return norm2(B[:,0]@A)
    raise ValueError(kind)
def fit(g,X,backend=None,tau=.25,ratio=32768,reps=1,order='symmetric',nonzero=False):
    s,b,_,_=pilots(g,X)
    f=learn(g,s,b,nonzero)
    if backend is None:return f.build(s).law(tau,reps,order)
    import sector_gates as gates
    code=gates.compile(g,s,f.planes(tau,reps,order))
    shots=int(ratio*g.M)
    counts=np.asarray(backend(code,shots))
    if counts.shape!=(g.M,) or counts.dtype.kind not in 'iu' or counts.min()<0 or counts.sum()!=shots:
        raise ValueError('Include every shot in exactly one cell')
    return counts/shots
