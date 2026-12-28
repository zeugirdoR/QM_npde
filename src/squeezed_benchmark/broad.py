"""Comparison on the entire smooth class. No simulated billions of samples."""
from math import sqrt,pi,exp,log,expm1,log1p
import numpy as np
from numpy.polynomial.legendre import leggauss
from setup_bench import vB,sI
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
kl=q*log(q/p0**2)+(1-q)*log((1-q)/(1-p0**2))
x,wt=leggauss(96)
x=(x+1)/2
wt=wt/2
def sizes(N):
    # Use two separate single-mode exposures for each control vector.
    assert N%160==0
    return N*9//10,N//40,N//40
def lower_k(N,k,noise=vB):
    y=k*k
    a2=min(1.,17/(y+1))
    b2=a2*exp(-y*noise/(1+noise))
    loss=b2/(2*(1+sqrt(1-b2)))
    return G*a2*(-expm1(-y))/2*exp(2*N*log1p(-loss))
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

if __name__=='__main__':
    v=sI/.9
    print('variance bound and KL',v,kl)
    # Suggested settings only. No optimizer is needed for the proof.
    for N,k,K,D in [(10**6,14.,14.45,16.),(10**7,15.5,16.7,23.),
                    (10**10,19.3826,22.262,50.20)]:
        lo=lower_k(N,k)
        print('N, k, K, D, Bell lower',N,k,K,D,lo)
        terms,var,fail,ub=upper(N,v,K,D,8192,True)
        print('upper parts',terms,var,fail)
        print('independent upper 512,2048,8192',upper(N,v,K,D,512),upper(N,v,K,D,2048),ub)
        print('relative separation (negative means inconclusive)',1-ub/lo)
        if N==10**10: assert ub<.001599 and lo>.001720
