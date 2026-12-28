"""Bounds, angular synthesis, and scalar random-projection checks."""
import numpy as np
from math import log, exp, sqrt, pi, comb, gamma
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
def certify(d,n,K,L,v):
    G=(4*pi)**(-d/2)
    R2=(.75*d+8)*G
    B=d*G
    k2=6*log(16*n)
    delta=4/sqrt(k2)
    assert delta<=1
    TV=sqrt(np.expm1(delta**2/16))
    low=G*(delta**2/2)*(-np.expm1(-k2))*(1-TV)
    area=2*pi**(d/2)/gamma(d/2)
    V=comb(L+d-1,d-1)*area*quad(lambda r:r**(d-1)*exp(v*r*r),0,K)[0]/(n*(2*pi)**d)
    b1=R2/(K*K)
    b2=B*K*K/((L+1)*(L+d-1))
    upper=b1+b2+V
    print('d,n,K,L,v',d,n,K,L,v)
    print('Radial bias, angular bias, variance',b1,b2,V)
    print('Quantum upper, coherent lower, certified fractional gap',upper, low, 1-upper/low)
    return upper,low
for d,n,K,L,v in [(2,10**7,18.4,303,.002),(2,10**7,17.6,289,.003),(4,10**16,26.,712,.002)]:
    q,c=certify(d,n,K,L,v)
    assert q<c
q,c=certify(2,10**7,18.4,303,.01)
assert q>c
r=.5*log(.5/.002)
print('Squeezing in dB, pair mean photons, absolute efficiency floor',10*np.log10(.5/.002),2*np.sinh(r)**2,1/(1+2*.002))
# Check the coherent comparison via quadrature, both signs and components.
# At baseline T=x+noise with x~N(0,1), variance of the extra noise = 1/5.
u=.2
assert abs(.25-u-1/(16*1.25))<1e-14
k=sqrt(6*log(16*10**7))
delta=4/k
phi=lambda x,V: np.exp(-x*x/(2*V))/sqrt(2*pi*V)
errors=[]
for t in np.linspace(-4,4,23):
    for sign in [-1,1]:
        integrated=quad(lambda x:phi(x,1)*phi(t-x,u)*(1+sign*delta*np.sin(k*x)),-12,12,epsabs=1e-13,epsrel=1e-13)[0]
        predicted=phi(t,1+u)*(1+sign*delta*exp(-k*k/12)*np.sin(k*t/(1+u)))
        errors.append(abs(predicted-integrated))
print('Maximum smoothed likelihood error',max(errors))
assert max(errors)<1e-11
# Independent check of the S=1 Sobolev radius and spatial weighting of the hard pair.
for D in [2,4,7]:
    avg=lambda f:quad(lambda x:np.exp(-x*x)/sqrt(pi)*f(x),-12,12,epsabs=1e-11)[0]
    mod=lambda x:1+delta*np.sin(k*x)
    moment=avg(lambda x:(x*x+(D-1)/2)*mod(x)**2)
    gradient=avg(lambda x:(delta*k*np.cos(k*x)-x*mod(x))**2+(D-1)/2*mod(x)**2)
    gcalc=D/2+delta**2*(D*(1-exp(-k*k))/4+k*k/2)
    assert abs(gradient-gcalc)<1e-9 and moment<=D and gradient<=(.75*D+8)
# Simulate one scalar Z per event and integrate the angularly truncated Fourier
# loss by Parseval. Standard D=2 normal truth has only a degree-zero harmonic.
rng=np.random.default_rng(81021)
K,L,n,v=3.,7,1024,.04
degrees=np.array([0]+[h for h in range(1,L+1) for _ in range(2)])
odd=degrees%2==1
N_even,N_odd=sum(~odd),sum(odd)
assert max(N_even,N_odd)==L+1
r,w=leggauss(28)
r=(r+1)*K/2
w=w*K/2*r/(2*pi)
radial_tail=exp(-K*K)/(4*pi)
e=np.exp(-2*(1+v)*r**2)
analytic=radial_tail+w@(np.exp(v*r*r)*((1+e)*N_even+(1-e)*N_odd)/2-np.exp(-r*r))/n
risks=[]
for _ in range(500):
    theta=rng.uniform(0,2*pi,n)
    X=rng.normal(size=(2,n))
    z=np.cos(theta)*X[0]+np.sin(theta)*X[1]+sqrt(v)*rng.normal(size=n)
    assert z.shape==(n,)
    harmonics=np.vstack([np.ones(n)]+[sqrt(2)*f(l*theta) for l in range(1,L+1) for f in [np.cos,np.sin]])
    arg=r[:,None]*z[None,:]
    est=np.empty((len(r),len(degrees)),complex)
    est[:,~odd]=np.cos(arg)@harmonics[~odd].T
    est[:,odd]=1j*(np.sin(arg)@harmonics[odd].T)
    est*=np.exp(v*r[:,None]**2/2)/n
    est[:,0]-=np.exp(-r*r/2)
    risks.append(w@(abs(est)**2).sum(axis=1)+radial_tail)
mc=np.mean(risks); se=np.std(risks,ddof=1)/sqrt(len(risks))
print('Gaussian random-projection exact MISE, simulated MISE, MC standard error',analytic,mc,se)
assert abs(mc-analytic)<5*se
