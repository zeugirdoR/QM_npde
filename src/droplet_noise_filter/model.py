"""Validation-based multivariate pilots and density queries."""
import numpy as np
from scipy.fft import fftn,ifftn
from functools import lru_cache
from itertools import combinations_with_replacement
import fast_control
from roots import Grid,validation_loss
EPS=1.e-6
STEPS=np.array([0.,1/64,1/16,1/4,1.,2.])
@lru_cache(None)
def bands(g):
    k=np.arange(g.M);r=np.zeros(g.M,int)
    for j in range(g.d):
        z=(k>>(g.bits*j))&(g.B-1)
        r=np.maximum(r,np.minimum(z,g.B-z))
    return np.searchsorted(np.r_[0,1<<np.arange(g.bits)],r)
def pilot(g,X,base='root'):
    """Select on training + validation. Return training pilot, refit, and validation distribution."""
    tr,va,n=g.split(X);h=va/va.sum()
    if base=='half':
        half=lambda n:(n+.5)/(n.sum()+.5*g.M)
        return half(tr),half(n),h
    keys=['fourier','cosine','empirical']+list(range(g.bits))
    train={k:fast_control._candidate(g,tr,k) for k in keys}
    key=min(keys,key=lambda k:validation_loss(train[k],va))
    p=train[key];q=fast_control._candidate(g,n,key)
    if base=='selector':return p,q,h
    assert base=='root'
    def roots(p,gains):
        sh=(g.B,)*g.d
        v=ifftn(np.sqrt(p).reshape(sh)).ravel()
        w=gains[:,bands(g)]*v
        r=fftn(w.reshape((-1,)+sh),axes=tuple(range(1,g.d+1))).real.reshape(-1,g.M)**2
        r/=r.sum(axis=1,keepdims=True)
        r[abs(r-p).sum(1)<=1.e-12]=p
        return r
    Y=np.vstack([p,roots(p,policies(g,tr))])
    err=1-np.sqrt(Y)@np.sqrt(h)
    j=int(np.flatnonzero(err<=err.min()+1.e-12)[0])
    return Y[j],(q if j==0 else roots(q,policies(g,n)[[j-1]])[0]),h
def query(g,p,Q):return g.M*p[g.labels(Q)]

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
def policies(g,n):
    """Finite library fixed before inspecting truth. Last choice is plug-in."""
    return np.array([[1.,*k] for k in combinations_with_replacement([1.,.5,0.],g.bits)]+[gains(g,n).tolist()])
