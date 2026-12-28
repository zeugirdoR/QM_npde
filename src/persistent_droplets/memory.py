"""Per-mode fixed-point interference in a coherently reused address register."""
from functools import lru_cache
from math import pi, cos, sin
import numpy as np
import bath
from roots import Grid,validation_loss
PHASE=np.exp(1j*pi/3)
KICK=pi/8
SHOTS=65536
KEYS=(('none',0.),)+tuple((b,a) for b in bath.BASES for a in bath.CUTOFFS)

def coefficients(s,delta=KICK,sign=1):
    """In order, vacuum flag labels 0,h and tagged flag labels k,k XOR h."""
    w=PHASE; eta=w-1
    t=np.sqrt(np.maximum(0.,1.-s*s))
    u=sign*cos(delta)*t; v=-1j*sign*sin(delta)*t
    dot=w*s*s+t*u
    return (w*s+eta*s*dot,eta*s*t*v,u+eta*t*dot,v+eta*t*t*v)

@lru_cache(None)
def cross_matrix(bits,basis):
    g=Grid(1,bits)
    U=np.column_stack([bath.F(g,basis,e,True) for e in np.eye(g.M)])
    return U*U[:,::-1].conj()

def cross(g,basis,y):
    # Tensor product of U[x,k] conj(U[x,k XOR h]). h=M-1.
    return bath.separable(g,cross_matrix(g.bits,basis),y)

def marginal(g,basis,c,s,delta=KICK,sign=1):
    A,D,B,C=coefficients(s,delta,sign)
    a,b,d,e=c*A,c*B,c*D,c*C
    q=abs(bath.F(g,basis,a,True))**2
    if delta!=0:
        q+=abs(bath.F(g,basis,d,True))**2
        q+=2*cross(g,basis,b*e[::-1].conj()).real
    q+=bath.diagonal(g,basis,abs(b)**2+abs(e)**2)
    if q.min() < -1.e-11 or abs(q.sum()-1)>2.e-10:
        raise ArithmeticError('Unnormalized output')
    return np.maximum(q,0.)

def law(g,basis,c,s,mode):
    if mode=='fresh':return bath.law(g,basis,c,s)
    if mode=='quiet':return marginal(g,basis,c,s,0.)
    if mode=='memory':return marginal(g,basis,c,s)
    if mode=='dephase':
        return .5*(marginal(g,basis,c,s)+marginal(g,basis,c,s,sign=-1))
    if mode=='reset':
        # Reset every bath wire before the phase pulse. T R0 T† then sees flag 0.
        # Its vacuum amplitude is 1 + (w-1)s². The rest is a unique tag k.
        # The previously incoherent diagonal part stays diagonal.
        a=1+(PHASE-1)*s*s
        z=c*s*a
        return abs(bath.F(g,basis,z,True))**2+bath.diagonal(g,basis,np.maximum(0.,abs(c)**2-abs(z)**2))
    if mode=='classical':
        # Direct real amplitude shrinkage, retaining only the s_k c_k coefficients.
        y=abs(bath.F(g,basis,s*c,True))**2
        return y/y.sum()
    raise KeyError(mode)

def path(g,n,mode='memory',only=None):
    x=bath.pilot(n);N=int(n.sum())
    if only is None or only[0]=='none':
        yield ('none',0.),x*x
    for b in bath.BASES:
        if only is not None and only[0]!=b:continue
        c=bath.F(g,b,x);p=abs(c)**2
        for a in bath.CUTOFFS:
            k=(b,a)
            if only is not None and tuple(only)!=k:continue
            s=bath.survival(p,bath.exposure(g,N,a))
            yield k,law(g,b,c,s,mode)

def refit(g,n,key,mode='memory'):
    return next(path(g,n,mode,key))[1]

def fit(g,X,mode='memory',meta=False):
    tr,v,n=g.split(X)
    rule=min(path(g,tr,mode),key=lambda x:validation_loss(x[1],v))[0]
    p=refit(g,n,rule,mode)
    return (p,rule) if meta else p

def acquire(g,X,rng,S=SHOTS):
    tr,v,n=g.split(X);log=[]
    def draw(p):
        y=rng.multinomial(S,p/p.sum())
        log.append(y)
        return y
    key=min(path(g,tr),key=lambda x:validation_loss((draw(x[1])+.5)/(S+.5*g.M),v))[0]
    q=refit(g,n,key)
    counts=draw(q)
    assert len(log)==18 and all(v.sum()==S for v in log)
    return counts/S,key,q,log
