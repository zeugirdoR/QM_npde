"""Reproduce analytical limits, a finite optical matrix check, and unconditional risks."""
import numpy as np
from numpy import pi, sqrt
from scipy.special import ive
from scipy.integrate import quad
import scipy,sys

n,d,floor=100000,.10,.94
ns=round(n*floor**2)
nc=n-ns
assert abs(ns/n-floor**2)<1e-14
def optical(m,N):
    r=sqrt(1-4*m*m)
    return 4*N/((1+r)*(4+r*N))
def sep(m):
    return 1/(2*(1-m*m))
def lower(F):
    return 1/(n*F+pi**2/d**2)
print('Versions',sys.version.split()[0],np.__version__,scipy.__version__)
print('Sensing and reference counts',ns,nc)
upper=1/(n*floor**4)
print('Quantum upper',upper)
for lbl,F in [('ideal product',sep(d)),('ideal classical light',optical(d,2))]:
    print(lbl,'F bound',F,'MSE lower',lower(F),'reduction',1-upper/lower(F),'gain threshold',(1/(n*lower(F)))**.25)
    assert upper<lower(F)
# Independent angular integral checks on the Jensen witness for the smooth family.
for m in [0.,.015,.1,-.1,.32,.48]:
    r=sqrt(1-4*m*m)
    w=lambda x: 1/(1+2*m*np.cos(2*x))
    A=quad(lambda x: 4*np.cos(2*x)**2*w(x),0,pi,epsabs=1e-11)[0]/pi
    B=quad(lambda x: np.sin(2*x)**2*w(x),0,pi,epsabs=1e-11)[0]/pi
    assert abs(A-4/((1+r)*r))<1e-10 and abs(B-1/(1+r))<1e-10
    for N in [.15,1.,2.,13.,44.]:
        t=A/(A+N*B)
        assert abs((1-t)**2*A+t*t*N*B-optical(m,N))<1e-9
print('Jensen witness and prior information verified')
assert abs(quad(lambda x: pi**2/d**3*np.sin(pi*x/(2*d))**2,-d,d)[0]-pi**2/d**2)<1e-9
def qfi(rho,drho):
    a,u=np.linalg.eigh(rho)
    D=u.T.conj()@drho@u
    den=a[:,None]+a[None,:]
    valid=den>1e-15
    return np.sum(2*abs(D[valid])**2/den[valid])
def F(m,prob,charge,spacing):
    v=sqrt(prob)
    derivative=np.outer(v,v)*(np.abs(charge[:,None]-charge[None,:])==spacing)
    return qfi(np.diag(prob)+m*derivative,derivative)
# Product input with probabilities a,c of the + rail in its two factors.
for m in [0.,d,-d]:
    computed=[]
    for a in np.linspace(.025,.975,21):
        for c in np.linspace(.025,.975,21):
            u,v=a*c,(1-a)*(1-c)
            test=F(m,np.array([u,1-u-v,v]),np.array([1,0,-1]),2)
            assert abs(test-4*u*v/((u+v)*(1-m*m)))<2e-12
            computed.append(test)
    print('Product grid, m, maximum, analytic upper',m,max(computed),sep(m))
    assert abs(max(computed)-sep(m))<2e-12
# Equal coherent rails of total intensity N have Skellam charge probabilities.
# Under the subfamily on [0,4 pi), only charge differences of 0 and +/-4
# survive. This numerical check concerns one specific probe, not the proof.
for N in [.5,2.,8.]:
    k=np.arange(-60,61)
    p=ive(np.abs(k),N)
    assert abs(p.sum()-1)<1e-13
    for m in [0.,d]:
        val=F(m,p,k,4)
        print('Equal coherent rails, N, m, QFI, analytic ceiling',N,m,val,optical(m,N))
        assert val<optical(m,N)+1e-10
# Ternary parity outcomes, unconditional fixed schedule. Each multinomial row
# represents an entire experiment. The squared errors use every row.
rng=np.random.default_rng(412101)
b,eta,V=.99,.98,.99
s=b*eta**2
gain=s*V
print('Pair survival, mean response, minimum efficiency at b=V=.99',s,gain,sqrt(floor/(b*V)))
def sums(N,q,t,reps):
    counts=rng.multinomial(N,[(s-q*t)/2,1-s,(s+q*t)/2],size=reps)
    assert np.all(counts.sum(axis=1)==N)
    return (counts[:,2]-counts[:,0])/N
reps=100000
print('Monte Carlo repeats per m',reps)
print('m        MSE           SE            bias          model bound')
for m in [0.,.09,.4,-.75,1.]:
    x=sums(ns,gain,m,reps)
    y=sums(nc,gain,1.,reps)
    errors=x/np.maximum(floor,y)-m
    risk=np.mean(errors**2)
    se=(errors**2).std(ddof=1)/sqrt(reps)
    specific=((s-gain**2*m*m)/ns+m*m*(s-gain**2)/nc)/floor**2
    print('%+.2f   %.8e  %.5e  %+.5e  %.8e'%(m,risk,se,errors.mean(),specific))
    assert specific<=upper and risk<specific+6*se
# A low-gain stress test, keeping the old decoder. At m=1 the estimator is biased.
bad=.85
x=sums(ns,bad,1.,reps)
y=sums(nc,bad,1.,reps)
errors=x/np.maximum(floor,y)-1
print('Gain .85, m=1, old floor, actual MSE and limiting bias',np.mean(errors**2),bad/floor-1)
assert np.mean(errors**2)>1e-3
