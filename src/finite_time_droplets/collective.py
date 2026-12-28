"""Collective exact-score model. Everything here runs on a classical CPU."""
from dataclasses import dataclass
import numpy as np
from scipy.fft import fftn,ifftn,dctn,idctn
from roots import Grid, target, validation_loss
from math import sqrt

def unit(x):
    return x/np.linalg.norm(x)

@dataclass
class Metric:
    grid:Grid
    family:str
    inv:np.ndarray
    def forward(self,x):
        data=x.reshape((self.grid.B,)*self.grid.d)
        return (fftn if self.family=='fourier' else dctn)(data,norm='ortho')
    def backward(self,x):
        return (ifftn if self.family=='fourier' else idctn)(x,norm='ortho').real.ravel()
    def B(self,x):return self.backward(self.forward(x)/self.inv)
    def solve(self,x):return self.backward(self.forward(x)*self.inv)

def model(grid,counts,key):
    """Raw count-only posterior score and a positive definite spectral penalty."""
    family,alpha,cut=key
    t=target(counts,alpha)
    m=Metric(grid,family,None)
    if family=='uniform':raise ValueError('Uniform is the zero-time model')
    if family in ('reflect','wrap'):
        m.family='cosine' if family=='reflect' else 'fourier'
        omega=np.arange(grid.B)*(np.pi/grid.B)*(1 if family=='reflect' else 2)
        eigenvalues=2-2*np.cos(omega)
        ell=sum(np.reshape(eigenvalues,(1,)*i+(grid.B,)+(1,)*(grid.d-1-i)) for i in range(grid.d))
        m.inv=1./(1.+cut*ell)
    else:
        c=m.forward(t)
        noise=1/(2*sqrt(counts.sum()+alpha*grid.M))
        if cut==0.:m.inv=np.ones_like(c.real)
        else:
            a=(abs(c)/(cut*noise))**6
            m.inv=np.maximum(1/32,a/(1+a))
        m.inv.flat[0]=1.
    return t,m

def optimum(t,m,tol=2.e-11):
    """Nonnegative cone solver via projected accelerated gradient on its dual.
    B^{-1} has spectrum in [min(inv),1]. Terminate on direct KKT residual.
    """
    h=m.solve(t)
    if h.min()>=0:return unit(h),0,0.
    z=np.zeros_like(t);a=z.copy()
    ratio=sqrt(m.inv.min())
    momentum=(1-ratio)/(1+ratio)
    for iteration in range(1,601):
        y=h+m.solve(a)
        zn=np.maximum(a-y,0)
        if iteration%5==0:
            v=h+m.solve(zn)
            res=np.max(abs(np.minimum(v,zn)))
            if res<tol:
                return unit(np.maximum(v,0)),iteration,float(res)
        a=zn+momentum*(zn-z)
        z=zn
    raise RuntimeError(('Nonnegative solve did not converge',res))

def stationary(g,n,key):
    if key[0]=='uniform':return np.full(g.M,1./sqrt(g.M)),0,0.
    return optimum(*model(g,n,key))

def path(g):
    yield ('uniform',.5,0.)
    for alpha in (.5,.05):
        yield ('cosine',alpha,0.)
        for basis in ('fourier','cosine'):
            for c in (1.,1.5,2.,2.5,3.,3.5,4.,5.,6.,8.):
                yield (basis,alpha,c)
        for basis in ('reflect','wrap'):
            for rho in (.015625,.0625,.25,1.,4.):
                yield (basis,alpha,rho)

def fit_all(g,X):
    tr,va,n=g.split(X)
    # Frozen dictionary. Select variants using only training and validation counts.
    scored=[]
    for key in path(g):
        v,iterations,error=stationary(g,tr,key)
        scored.append((float(validation_loss(v*v,va)),key))
    choices={
      'collective':lambda k:True,
      'half':lambda k:k[1]==.5,
      'laplacian':lambda k:k[0] in ('reflect','wrap','uniform') or k[2]==0.,
      'raw':lambda k:k[1]==.5 and k[0]!='uniform' and k[2]==0.}
    out={}
    cached={}
    for name,allowed in choices.items():
        _,key=min((s,k) for s,k in scored if allowed(k))
        if key not in cached:cached[key]=stationary(g,n,key)
        v,it,error=cached[key]
        out[name]=(v,dict(rule=key,iterations=it,kkt=error))
    return out

def fit(g,X):
    a=fit_all(g,X)['collective'][0]
    return a*a

def objective(psi,t,metric):
    bp=metric.B(psi)
    z=float(psi@bp)
    s=float(t@psi)
    return s/sqrt(z),(t-(s/z)*bp)/sqrt(z)

def feedback(psi,t,metric,gamma=1.,wall=0.):
    # Positive orthant tangent projection at a zero component.
    A,u=objective(psi,t,metric)
    projected=np.where((psi<=wall)&(u<0),0.,u)
    # Complete-graph sum is a rank-two action. Add all one-bit edges for
    # genuinely noncommuting dynamics outside that plane.
    v=projected*(psi@psi)-psi*(projected@psi)
    g=metric.grid
    idx=np.arange(g.M)
    w=gamma*g.M/g.m
    for bit in range(g.m):
        j=idx^(1<<bit)
        v+=w*(projected*psi[j]-projected[j]*psi)*psi[j]
    return v
