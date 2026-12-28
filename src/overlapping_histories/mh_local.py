"""Matrix-free approximations for the many-excitation echo. Logical bit 0 is fastest."""
from functools import lru_cache
import numpy as np

def table(m,bits,L):
    ell,j=np.ogrid[:L,:m]
    return ((-1.)**((ell+j)%2) * np.exp2(-(j%bits)) * (1.+.25*np.cos((ell+1)*(j+1))))

def _m(p):
    D=p.shape[-1];m=D.bit_length()-1
    if D!=1<<m:raise ValueError('Last axis must have power-of-two length')
    return m

@lru_cache(maxsize=64)
def phases(m,bits,L):
    # G[j,2*right+left] is the signed sum of the j-drive histories.
    G=np.zeros((m,4));d=table(m,bits,L)
    for j in range(m):
        sign=np.ones(4)
        for ell in range(L):
            G[j]+=sign*d[ell,j]
            if j>0 and ((j-1)&1)==(ell&1):sign[1::2]*=-1
            if j+1<m and (j&1)==(ell&1):sign[2:]*=-1
    G.setflags(write=False)
    return G

def _site(p,j,r):
    # r may be scalar or table indexed by neighboring bit values.
    m=_m(p);h=1<<j
    v=p.reshape(-1,2,h)
    if np.ndim(r):
        # Rows enumerate upper bits, columns lower bits. Repeated data batches
        # go in the leading row axes, so this also works at the two boundaries.
        upper=(np.arange(v.shape[0])&1)[:,None] if j+1<m else 0
        lower=(np.arange(h)>>(j-1))[None,:] if j else 0
        r=r[lower+2*upper]
    delta=r*(v[:,1]-v[:,0])
    v[:,0]+=delta;v[:,1]-=delta

def local(p,bits,a,tau,L):
    """Positive symmetric resummation of all order-a² transfer terms, O(mD) for one law."""
    p=np.asarray(p,dtype=np.float64);m=_m(p)
    r=np.sin(.5*tau)**2 * np.sin(2.*a*phases(m,bits,L))**2
    f=p.copy(order='C');b=p.copy(order='C')
    for j in range(m):
        _site(f,j,r[j]);_site(b,m-1-j,r[m-1-j])
    return (f+b)*.5

def dephased(p,bits,a,L):
    """Exact computational-basis dephasing after every elementary mixing gate."""
    y=np.array(p,dtype=np.float64,order='C',copy=True);m=_m(y)
    for j,r in enumerate(.5*(1.-np.prod(np.cos(2.*a*table(m,bits,L))**2,axis=0))):
        _site(y,j,r)
    return y

def no_collision(p,bits,a,tau,L):
    """Exact answer with all collision gates removed."""
    y=np.array(p,dtype=np.float64,order='C',copy=True);m=_m(y)
    for j,r in enumerate(np.sin(.5*tau)**2 * np.sin(2.*a*table(m,bits,L).sum(0))**2):
        _site(y,j,r)
    return y

def local_many(P,bits,a,tau,L):
    return local(P,bits,a,tau,L)
