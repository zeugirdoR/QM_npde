"""Off-diagonal simultaneous transport on staggered and multiscale matchings."""
import numpy as np
from math import pi
from functools import lru_cache
def sequence(name,m):
    a=('A',pi/2);b=('B',-pi/4)
    s=[a,b]
    if name=='base':return []
    if name=='A':return [a]
    if name=='AB':return s
    if name=='BA':return s[::-1]
    if name=='weak':return [(u,x/3) for u,x in s]
    if name=='repeat':return s*4
    if name=='wide':return [(j,pi/2) for j in range(1,m-1)]+s
    if name=='wide_rev':return sequence('wide',m)[::-1]
    if name=='wide_weak':return [(j,t/np.sqrt(m)) for j,t in sequence('wide',m)]
    raise KeyError(name)
def shift(D,r):
    i=np.arange(D)
    return (i+r*(1-2*(i&1)))%D
def perm(D,t):
    if isinstance(t,int):return np.arange(D)^(1<<t)
    return shift(D,1 if t=='A' else -1)
def ab(theta):
    z=np.exp(-1j*theta)
    return (1+z)/2,(1-z)/2
def reflect(M,v):
    # R M R^T. No conjugation of the pure-state matrix.
    M=M-2*np.outer(v,v.conj()@M)
    return M-2*np.outer(M@v.conj(),v)
def direct(v,seq,ref=True):
    D=len(v);M=np.outer(v,v)
    for pulse,t in seq:
        p=perm(D,pulse);a,b=ab(t)
        M=a*M+b*M[np.ix_(p,p)]
        np.fill_diagonal(M,v**2)
    return reflect(M,v) if ref else M
def obs(M,v):
    return np.einsum('ij,ij->i',M,M.conj()).real,M@v.conj()
def orbit(D,seq):
    c={0:1.+0j}
    for pulse,t in seq:
        if pulse not in ('A','B'):raise ValueError('use the multiscale evaluator')
        a,b=ab(t);sigma=1 if pulse=='A' else -1
        alt={}
        for r,w in c.items():
            q=(r+sigma*(1-2*(r&1)))%D
            alt[r]=alt.get(r,0j)+a*w;alt[q]=alt.get(q,0j)+b*w
        c=alt
    return c
def factors(v,seq):
    D=len(v);c=orbit(D,seq);z=np.array(list(c.values()))
    # map input i to position i+(-1)^i r; assign, don't gather for even r
    V=np.empty((D,len(c)),complex)
    for j,r in enumerate(c):
        V[shift(D,r),j]=v
    h=v*v-(V*V)@z
    W=V-2*np.outer(v,v.conj()@V)
    u=h*v.conj()
    U=np.column_stack((W,v,u))
    C=np.diag(np.r_[z,4*np.vdot(v,u),0j])
    C[-1,-2]=C[-2,-1]=-2
    return U,C,h
def compact(v,seq):
    if not seq:return abs(v)**2,v.copy()
    U,C,h=factors(v,seq)
    X=U@C;G=U.T@U.conj()
    q=((X@G)*X.conj()).sum(1).real+abs(h)**2+2*(h.conj()*(X*U).sum(1)).real
    g=X@(U.T@v.conj())+h*v.conj()
    return q,g
def run(v,name):
    seq=sequence(name,len(v).bit_length()-1)
    if name.startswith('wide'):q,g=obs(direct(v,seq),v)
    else:q,g=compact(v,seq)
    assert abs(q.sum()-1)<1.e-9 and q.min()>-1.e-10 and max(abs(g)**2-q)<1.e-10
    return q.clip(min=0.)/q.clip(min=0.).sum(),g
