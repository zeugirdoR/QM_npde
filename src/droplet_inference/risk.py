"""Exact-risk integrals for isotropic kernels. Bandwidth is oracle-selected.
The true density is the equal mixture of N(+a e1,I) and N(-a e1,I).
Integrated risk is divided by the true integrated squared density or gradient.
"""
from math import gamma, pi
from scipy.special import hyp0f1, roots_genlaguerre
from scipy.optimize import minimize_scalar
from functools import lru_cache
import numpy as np

def relative_roughness(d, j, m):
    """R_j(kernel)/R_j(Gaussian), order j in {0,1}. m=0 denotes Gaussian."""
    t=d/2
    if m==0: return 1.
    if m==1: return 2*gamma(t+2)/(t+2)*(2/(t+2))**t
    if m!=2 or j not in (0,1): raise ValueError('Unknown kernel or order')
    b=6*gamma(t+3)/((t+3)*(t+4))*(2/(t+3))**t
    return b*(2*(t+4)/(3*(t+3)))**j

def asymptotic(d,j,m):
    return relative_roughness(d,j,m)**(4/(d+2*j+4))

@lru_cache(None)
def quadrature(d,j,a,order):
    u,w=roots_genlaguerre(order,d/2+j-1)
    w=w/gamma(d/2+j)
    if a: w=w*(1+hyp0f1(d/2,-a*a*u))/2
    return u,w

def risk(h,d,j,n,m,a=0.,order=96):
    u,w=quadrature(d,j,a,order)
    if m==0:
        phi=np.exp(-.5*h*h*u)
    else:
        phi=hyp0f1(1+d/2+m,-.25*(d+2*m+2)*h*h*u)
    squared_bias=w@((1-phi)**2)
    variance=(relative_roughness(d,j,m)*h**(-d-2*j)-w@(phi**2))/n
    return (squared_bias+variance)/w.sum()

def optimum(d,j,n,m,a,order=96):
    # Locate the lowest grid point before refining its neighborhood.
    hs=np.geomspace(.015,2.5,61)
    values=[risk(h,d,j,n,m,a,order) for h in hs]
    i=np.argmin(values)
    assert 0<i<len(hs)-1
    result=minimize_scalar(risk,args=(d,j,n,m,a,order),bounds=(hs[i-1],hs[i+1]),
                           method='bounded',options={'xatol':1e-11})
    assert result.success and result.fun<=values[i]+1e-10
    return result.x,result.fun

def check():
    for j in (0,1):
        for d in (1,2,3,6,10):
            for h in (.15,.45,1.):
                n=500
                exact=1-2*(1+h*h/2)**(-d/2-j)+(1-1/n)*(1+h*h)**(-d/2-j)+h**(-d-2*j)/n
                assert np.isclose(risk(h,d,j,n,0),exact,rtol=2e-12,atol=1e-13)
            a=[asymptotic(d,j,m) for m in (0,1,2)]
            print('d=%d j=%d asymptotic D/G %.7f D/E %.7f'%(d,j,a[2],a[2]/a[1]))
    for a in (0.,2.):
        for j in (0,1):
            for n in (200,1000,10000,1000000):
                opt=[optimum(6,j,n,m,a) for m in (0,1,2)]
                fine=[optimum(6,j,n,m,a,160) for m in (0,1,2)]
                assert np.allclose(np.array(opt)[:,1],np.array(fine)[:,1],rtol=1e-9,atol=1e-12)
                g,e,b=[v for h,v in opt]
                print('a=%g j=%d n=%d   G %.7f E %.7f D %.7f  D/G %.6f D/E %.6f'%(a,j,n,g,e,b,b/g,b/e))
                if a==2 and n==1000: print('  bandwidths', [round(h,7) for h,v in opt])

if __name__=='__main__': check()
