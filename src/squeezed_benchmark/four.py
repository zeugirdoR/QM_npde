"""Equal photon comparison for a four-direction density family."""
from math import pi,exp,log,sqrt
import numpy as np
eta=.931
g=sqrt(.9)
p0=.99
Q=.95
s=.059
v=s/g**2
E=162/19
ell=1/eta-1
k=4.
U=np.stack((np.cos(np.arange(4)*pi/4),np.sin(np.arange(4)*pi/4)),axis=1)
G0=1/(4*pi)
def gram(t):
    return (np.exp(-k*k*t*(1-U@U.T))-np.exp(-k*k*t*(1+U@U.T)))/2
G=gram(1.)
H=G0*gram(.5)
Gi=np.linalg.inv(G)
L=Gi@H@Gi
def maxeig(X):return np.linalg.eigvalsh(X)[-1]
def qfi_cap(M=2048,efficiency=eta):
    ell=1/efficiency-1
    c=1+ell/4
    q=1/(16*efficiency**2)
    def lam1(z):
        return 1-1/(c+z/4-4*q*z/(1+4*c*z))
    def lam2(z):
        return 1-1/(c+.25/z-4*q/(4*c+z))
    edges=np.linspace(0,1,M+1)
    zmin=np.clip(ell/(4*c),edges[:-1],edges[1:])
    a=lam1(zmin)
    b=lam2(edges[1:])
    return np.max((np.exp(-k*k*a/2)+np.exp(-k*k*b/2))**2/4)
# Upper bound rounded upwards from the interval estimate.
cap=.189
assert qfi_cap()<cap
def lower(N,h,ceiling=cap):
    den=2*N*ceiling/(1-4*h)+4*pi**2/h**2
    return np.sqrt(np.linalg.eigvalsh(H)).sum()**2/den
def upper(N,h,detail=False,noise=s):
    s=noise
    v=noise/g**2
    # In all comparisons the entangled receiver pays for calibration, while
    # product probes are given all slots and exact alignment and gain.
    n=N*9//10; m0=mg=N//20
    assert n+m0+mg==N and mg%4==0
    j=g/(2-g)
    rad=2*k*(1-g)/g
    d=k*sqrt(2-sqrt(2))
    T=k*k*v
    m=Q*m0-1
    J=exp(T*T/(m-2*T))
    D=.5*(1+exp(-.5*(2*k*j)**2)+4*h*exp(-.5*(2*k*j-k)**2))
    O=exp(-.5*(j*d)**2)+4*h
    var=J*exp(T)*(D*np.trace(L)+O*(abs(L).sum()-np.trace(L)))/(n*p0**2)
    # For each competitor direction at most one of the two shifted kernels
    # can contribute to the absolute value of their difference.
    C=exp(-.5*(k*j)**2)+h*(1+3*exp(-.5*(d-rad)**2))/2
    dA=sqrt(8*s/(Q*mg*25))
    db=sqrt(T/(Q*m0))
    dp=sqrt(p0*(1-p0)/(mg+m0))
    terms=[4*h*exp(-.5)*k*dA/g,db*exp(-.5*(k*j)**2)+sqrt(3)*db*db*h,C*dp/p0,C*T/p0*sqrt(J/(m-2*T))]
    bias=4*maxeig(L)*sum(terms)**2
    kl=Q*log(Q/p0)+(1-Q)*log((1-Q)/(1-p0))
    bad=(exp(-m0*kl)+4*exp(-mg*kl/4))*16*h*h*maxeig(H)
    if detail:print('D, O, C, bias terms, variance, squared bias, failure budget',D,O,C,terms,var,bias,bad)
    return var+bias+bad
def member(h):
    # Use triangle inequality on derivatives of standard Gaussian times the modulating factor
    return (1+4*h)**2, (1+4*h*(1+k))**2
def feature_bounds(N,h=.03):
    # Here the optical response is known but the independent acquisition rate p is estimated.
    # The upper is uniform over every probability distribution on R^2.
    T=k*k*(1/19+ell)/2
    var=4*np.cosh(T)/(.9*N*p0**2)
    live=4*p0*(1-p0)/(.1*N*p0**2)
    lo=np.trace(G)**2/(2*N*cap/(1-4*h)+4*pi**2/h**2)
    return var,live,lo

if __name__=='__main__':
    print('Photon budget, eta, v upper',E,eta,v)
    print('G eigenvalues',np.linalg.eigvalsh(G))
    print('H eigenvalues',np.linalg.eigvalsh(H))
    print('L trace, offdiag, largest eigenvalue',np.trace(L),abs(L).sum()-np.trace(L),maxeig(L))
    print('Bounds from 64, 512, 2048 and 8192 cells',*[qfi_cap(M) for M in (64,512,2048,8192)])
    for N in [100000,1000000,10000000]:
        for h in [.015,.02,.025,.03,.035]:
            u=upper(N,h,N==1000000 and h==.03);l=lower(N,h)
            print(N,h,u,l,1-u/l)
    print('Weighted norm and gradient bounds/G0',member(.03))

    var,live,lo=feature_bounds(10**6)
    print('Broad class four sine features with known gain, offset and noise, estimated p')
    print('variance, squared bias, upper, lower, separation',var,live,var+live,lo,1-(var+live)/lo)
    assert var+live<lo

    print('N, upper, lower, relative separation')
    for N in [100000,400000,500000,1000000,10000000]:
        u=upper(N,.03); l=lower(N,.03)
        print(N,u,l,1-u/l)
    print('eta, s, cap, upper, lower, relative separation')
    for eta2 in [.90,.91,.92,.931,.94,.95,.98]:
        s2=(eta2/19+1-eta2)/2
        bound=np.ceil(qfi_cap(2048,eta2)*1000)/1000
        u=upper(10**6,.03,noise=s2)
        l=lower(10**6,.03,ceiling=bound)
        print(eta2,s2,bound,u,l,1-u/l)
