"""Exact compressed dynamics for two stored spectra. No D-by-D state in the estimator."""
from functools import lru_cache
import numpy as np
from roots import fwht
import adaptive
def mix(z,back=False):
    a,b=z[0::2],z[1::2]
    v=np.empty_like(z)
    if not back:v[0::2]=a-1j*b;v[1::2]=a+1j*b
    else:v[0::2]=a+b;v[1::2]=1j*(a-b)
    return v/np.sqrt(2)
@lru_cache(None)
def phase(D,kind):
    k=np.arange(D);m=int(np.log2(D))
    if kind=='equal':return np.where(k==0,-1.,1.).astype(complex)
    if kind=='far':
        w=np.array([i.bit_count() for i in range(D)])
        return np.exp(1j*np.pi*(w/m-.5))
    if kind=='base':return np.ones(D,complex)
    raise ValueError(kind)
@lru_cache(None)
def kernel(D,kind,t):
    return fwht(phase(D,kind)**t)/D
def conv(kind,t,v):
    if t==0:return np.full(len(v),np.sum(v))
    if kind=='equal':return v.sum()-2*v if t%2 else np.full(len(v),v.sum())
    return fwht(kernel(len(v),kind,t)*fwht(v))
def row(p,kind,a,b):
    # F_ij=sum_t K_ij^t (a[t,i]+b[t,j]). Sum over j with weight p_j.
    return sum(x*conv(kind,t,p)+conv(kind,t,p*y) for t,(x,y) in enumerate(zip(a,b)))
def compressed(p,kind,L,reverse=False,full=False):
    if kind=='base' or L==0:return (p.copy(),np.ones_like(p,dtype=complex))
    D=len(p);one=np.ones(D,complex);zero=np.zeros(D,complex)
    a=[one];b=[zero];q=p.copy()
    for _ in range(L):
        if not reverse:a=[zero]+a;b=[zero]+b
        # left pulse I - 2P; update the first-register marginal before changing F
        m=row(p,kind,b,a)
        weight=p*m.conj()
        q+=4*p*(np.dot(p,abs(m)**2)-row(weight,kind,a,b).real)
        b[0]=b[0]-2*m
        # right pulse is local to the traced-out memory
        a[0]=a[0]-2*row(p,kind,a,b)
        if reverse:a=[zero]+a;b=[zero]+b
    gain=row(p,kind,a,b)
    assert q.min()>-2.e-11 and abs(q.sum()-1.)<5.e-10 and max(p*abs(gain)**2-q)<2e-10
    q=np.maximum(q,0.);q/=q.sum()
    if full:return q,gain,a,b
    return q,gain
def explicit(p,kind,L,reverse=False):
    k=np.arange(len(p));K=phase(len(p),kind)[k[:,None]^k[None,:]]
    F=np.ones_like(K)
    for t in range(L):
        if not reverse:F*=K
        F-=2*(p@F)[None,:]
        F-=2*(F@p)[:,None]
        if reverse:F*=K
    return p*(abs(F)**2@p),F@p,F
def phase_law(q,zout,S,ids,theta):
    r=np.zeros_like(zout);r[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
    v=q+abs(r)**2;x=2*(zout*np.conj(r)).real/np.sqrt(S)
    return np.stack((v+x,v-x))/4
def shot(q,zout,S,ids,R,rng):
    if len(ids)==0:return np.array([],complex)
    y=np.zeros(len(ids),complex)
    for j in (0,1):
        law=phase_law(q,zout,S,ids,j*np.pi/2)[:,ids].ravel()
        assert min(law)>-1e-10 and law.sum()<1+1e-10
        p=np.maximum(np.r_[law,1.-law.sum()],0.)
        k=p.argmax();p[k],p[-1]=p[-1],p[k]
        v=rng.multinomial(R,p/p.sum());v[k],v[-1]=v[-1],v[k]
        x,y1=v[:-1].reshape(2,-1)
        y+=(1j**j)*(x-y1)*np.sqrt(S*len(ids))/R
    return y
def calc(z,S,kind,L,rev=False):
    if S<=0:return np.zeros(len(z)),z.copy()
    q,g=compressed(abs(z)**2/S,kind,L,rev)
    return q,z*g
def get(q,y,S,n,tau,rng,allowed=None):
    T,c,R=adaptive.budget(S,tau,len(y),n)
    if T==0:return np.empty(0,int),np.empty(0,complex),0,0,0
    ct=rng.multinomial(T,q/q.sum());ids=adaptive.screen(ct,c,allowed)
    w=shot(q,y,S,ids,R,rng)
    keep=abs(w)>=tau
    return ids[keep],w[keep],T,R if len(ids) else 0,len(ids)
def decode(pair,ids,x,D):
    if not pair:return ids,x
    y=np.zeros(D,complex);y[ids]=x;y=mix(y,True)
    idx=np.flatnonzero(abs(y)>1e-15)
    return idx,y[idx]
MODES={'base':('base',0,False,False),'equal':('equal',1,False,False),
'equal3':('equal',3,False,False),'far':('far',1,False,False),
'far3':('far',3,False,False),'rev':('far',1,True,False),
'beam':('base',0,False,True),'beam_equal':('equal',1,False,True),
'beam_far':('far',1,False,True)}
