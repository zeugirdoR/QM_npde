"""Single-cut reference estimators from the previous spectral study."""
import numpy as np
import many
def length(d):return 1+d//2

def schedule(n,a,b):
    """n partial swaps with n-1 phase gates. Final CD phase is unobserved."""
    return [('S',float(a)) if j%2==0 else ('Z',float(b)) for j in range(2*n-1)]

def check(q):
    if np.min(q)<-2e-10 or np.max(abs(q.sum(axis=-1)-1))>2e-9:raise ArithmeticError('invalid probability')
    y=np.maximum(0.,q);return y/y.sum(-1,keepdims=True)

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

def small(p,k,n,a,b):
    """Analytical classical truncation through second order in the swap angle."""
    X=np.sqrt(p.reshape(-1,1<<k).T)
    r=X@X.T;y=r@X;H=(y*y-X*(r@y)).T.ravel()
    W=abs(np.exp(2j*b*np.arange(n)).sum())**2
    q=np.maximum(p+a*a*(W*(many.product(p,k)-p)+(n*n-W)*H),0.)
    return q/q.sum()
