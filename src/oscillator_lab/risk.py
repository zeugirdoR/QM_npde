"""Finite all-slot upper and coherent-light lower bounds. Units are complex amplitude."""
from math import sqrt,pi,exp,log,expm1,log1p,ceil
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize,minimize_scalar,brentq
from numpy.polynomial.legendre import leggauss
G=1/(4*pi)
R=sqrt(9.5*G)
Rc=sqrt(8.75*G)
B=2*G
M=sqrt(2*sqrt(G)*R) # upper bound on density L2 norm
g=sqrt(.9)
jmin=g/(2-g)
p0=.99
ref=5.
q=.95
kl=q*log(q/p0)+(1-q)*log((1-q)/(1-p0))
x,wt=leggauss(96)
x=(x+1)/2
wt=wt/2
def sizes(N):
    # 10% controls, half for zero and half for gain
    m0=N//20
    mg=4*(N//80)
    return N-m0-mg,m0,mg
def lower_k(N,k):
    y=k*k
    a2=min(1.,17/(y+1))
    b2=a2*exp(-y/6)
    loss=b2/(2*(1+sqrt(1-b2)))
    return G*a2*(-expm1(-y))/2*exp(2*N*log1p(-loss))
@lru_cache(None)
def lower(N):
    sol=minimize_scalar(lambda k:-lower_k(N,k),bounds=(4.,20.),method='bounded')
    k=round(sol.x,4)
    return k,lower_k(N,k)
def maxweights(r,K,D):
    # Here r can be an array with each column maximizing a different degree.
    ell=np.arange(1,int(K*D/2)+1)
    W=np.maximum(0,1-np.sqrt((r/K)**2+(ell[None,:]/(D*r))**2))**2
    return W
def integral(K,D,v,cells=0):
    if cells==0:
        r=K*x
        H=(1-x)**2
        if D:
            W=maxweights(r[:,None],K,D)
            H=np.maximum(H+2*W[:,1::2].sum(axis=1),2*W[:,::2].sum(axis=1))
        return (wt@(K*r*np.exp(v*r*r)*H))/(2*pi)
    # Analytic upper sum on cells. Each squared weight is replaced by
    # its maximum in the cell and the remaining exponential is integrated.
    edges=np.linspace(0,K,cells+1)
    a,b=edges[:-1],edges[1:]
    H=(1-a/K)**2
    if D:
        ell=np.arange(1,int(K*D/2)+1)
        rc=np.maximum(a[:,None],np.minimum(b[:,None],np.sqrt(ell*K/D)))
        W=maxweights(rc,K,D)
        H=np.maximum(H+2*W[:,1::2].sum(axis=1),2*W[:,::2].sum(axis=1))
    return H@(np.exp(v*a*a)*np.expm1(v*(b*b-a*a)))/(4*pi*v)
def upper(N,v,K,D=0,cells=0,details=False):
    n,m0,mg=sizes(N)
    s=g*g*v
    m=q*m0-1
    T=v*K*K
    if m<=2*T: return float('inf')
    J=exp(T*T/(m-2*T))
    da=sqrt(8*s/(q*mg*ref**2))/g
    db=sqrt(2*s/(q*m0))/g
    terms=dict(taper=sqrt((Rc/K)**2+(B/D**2 if D else 0)),
               matrix=K*sqrt(B)*da/(4*jmin),
               offset=R*db/jmin**2,
               live=M*sqrt(p0*(1-p0)/(mg+m0))/(p0*jmin),
               covariance=v*K*R*sqrt(J/(m-2*T))/(4*p0*jmin**2))
    variance=J*integral(K,D,v,cells)/(n*p0**2)
    fail=4*M*M*(exp(-m0*kl)+4*exp(-(mg//4)*kl))
    total=sum(terms.values())**2+variance+fail
    if details: return terms,variance,fail,total
    return total
@lru_cache(None)
def design(N,v,scalar=False):
    # Search is for a good setting only. Bounds are independently evaluated
    # at the printed settings using analytic cell maxima.
    if scalar:
        sol=minimize(lambda a:upper(N,v,a[0],a[1]),[sqrt(7/v),20],method='Nelder-Mead',
            options={'maxiter':190,'xatol':1e-6})
        K,D=sol.x
    else:
        sol=minimize_scalar(lambda k:upper(N,v,k),bounds=(1.,min(38.,sqrt(32/v))),method='bounded')
        K,D=sol.x,0.
    return round(K,3),round(D,3)
def check(N,v,scalar=False,cells=8192):
    k,c=lower(N)
    K,D=design(N,v,scalar)
    u=upper(N,v,K,D,cells=cells)
    quad=upper(N,v,K,D)
    assert u>quad-2e-9
    return K,D,u,c,1-u/c
def frontier(N,scalar):
    def diff(v):
        K,D=design(N,v,scalar)
        return upper(N,v,K,D)-lower(N)[1]
    return brentq(diff,.003,.24,xtol=1e-7)
if __name__=='__main__':
    print('G, R, Rc, B, M, jmin, KL',G,R,Rc,B,M,jmin,kl)
    for N in (100000,1000000,10000000,100000000):
        print('Scheduled slots',N,'k,lower',lower(N),'n,zero,gain',sizes(N))
        for v in (.05,.06,.08,.10,.5*10**(-4.78/10)/.90):
            for scalar in (False,True):
                K,D,u,c,gap=check(N,v,scalar)
                print(f'v={v:.8f} K={K:6.3f} D={D:6.3f} upper={u:.10f} gap={100*gap:6.2f}%')
                if v==.06: print(upper(N,v,K,D,8192,True))
        for flag in [False,True]:
            vf=frontier(N,flag)
            print('Approximate crossover for scalar =',flag,'v',vf,'dB at detector for G=.9',-10*log(1.8*vf,10))
