"""Distributed Droplet density test. All variables here are dimensionless.
Requires Python 3 and NumPy only. No measurement result is filtered.
"""
from itertools import product
import numpy as np
from math import pi, sqrt
rng=np.random.default_rng(220926)
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
I=np.eye(2)
C=3/pi
base=C*33/128
scale=C*sqrt(2)/16
s=np.arctanh(.25)
r=1/sqrt(2*np.cosh(s))
cl=.5-16/pi**4
one=.5-2/pi**2
visibility=8/pi**2

def axis(t):
    return np.cos(t)*Z+np.sin(t)*X

def kernel(theta,phi):
    z=r*np.array([np.cos(phi/2),np.sin(phi/2)])
    def component(beta):
        G=np.cosh(s)*I-np.sinh(s)*axis(beta)
        assert abs(np.linalg.det(G)-1)<2.e-15
        return C*max(0.,1-z@G@z)**2
    return .5*(component(theta+pi/4)+component(theta-pi/4))

def bell():
    # Evolve a two-state-exchange Hamiltonian, starting in |01>.
    J=(np.kron(X,X)+np.kron(Y,Y))/2
    e,V=np.linalg.eigh(J)
    U=(V*np.exp(-1j*pi*e/4))@V.conj().T
    state=np.kron(np.diag([1.,1j]),X)@U@np.array([0.,1.,0.,0.])
    assert np.linalg.norm(state-np.array([1.,0.,0.,1.])/sqrt(2))<1.e-14
    return state

def measurement(state,t,p):
    signs=np.array(list(product([1,-1],repeat=2)))
    probs=np.array([np.vdot(state,np.kron((I+a*axis(t))/2,(I+b*axis(p))/2)@state).real for a,b in signs])
    assert min(probs)>-1.e-15 and abs(sum(probs)-1)<2.e-15
    return probs,signs.prod(axis=1)

def exact():
    state=bell()
    worst=np.zeros(5)
    for t,p in rng.uniform(0,2*pi,(2048,2)):
        truth=kernel(t,p)
        c=np.cos(t-p)
        prob,ab=measurement(state,t,p)
        u,v=[np.array([np.cos(w),np.sin(w)]) for w in (t,p)]
        central=np.linalg.norm(u+v)**2/4
        errs=[truth-base-scale*c,prob@ab-c,prob@((ab/2-c)**2)-.25,
              central-(1+c)/2,prob@((base+scale*ab/2-truth)**2)/scale**2-.25]
        worst=np.maximum(worst,np.abs(errs))
    print('h=1  F0, Delta, radius',base,scale,r)
    print('2048 angle pairs. Max discrepancies in density, parity, risk, central-wave law, rescaled risk')
    print(worst)
    assert worst.max()<2.e-13

def exhaustive(n):
    """Enumerate both binary partitions and optimize four real outputs by conditional means."""
    angles=np.arange(n)*(2*pi/n)
    c=np.cos(angles[:,None]-angles[None,:])
    # The label complement has identical risk. Fix the first item to zero.
    codes=((np.arange(2**(n-1))[:,None]>>np.arange(n))&1).astype(float)
    sizes=codes.sum(axis=1)
    bivariate=np.zeros((len(codes),len(codes)))
    A=[codes,1-codes]
    counts=[sizes,n-sizes]
    for i,j in product(range(2),repeat=2):
        weights=counts[i][:,None]*counts[j][None,:]
        sums=A[i]@c@A[j].T
        bivariate+=np.divide(sums**2,weights,out=np.zeros_like(weights),where=weights>0)/n**2
    best=np.mean(c*c)-bivariate.max()
    best_pair=np.unravel_index(bivariate.argmax(),bivariate.shape)
    # Also allow one side the full query and an arbitrary real decoder per angle.
    explained=0.
    for mat,count in zip(A,counts):
        sums=(mat@c)**2
        explained+=np.divide(sums.sum(axis=1),count,out=np.zeros_like(count),where=count>0)/n**2
    unilateral=np.mean(c*c)-explained.max()
    R=2/(n*np.sin(pi/n))
    assert abs(best-(.5-R**4))<1.e-12
    assert abs(unilateral-(.5-R**2/2))<1.e-12
    print(f'{n:2d} angles, {len(codes)**2:9,d} encoder pairs, two bits {best:.9f}, private query {unilateral:.9f}. Best class sizes {sizes[list(best_pair)]}')

def noisy_trials(v,eta,n=300000):
    t,p=rng.uniform(0,2*pi,(2,n))
    c=np.cos(t-p)
    a=rng.choice([-1,1],n)
    b=a*np.where(rng.random(n)<.5*(1+v*c),1,-1)
    # Replace missing outcomes locally. NO joint visibility flag is sent.
    a=np.where(rng.random(n)<eta,a,rng.choice([-1,1],n))
    b=np.where(rng.random(n)<eta,b,rng.choice([-1,1],n))
    w=v*eta**2
    pred=w*a*b/2
    mse=np.mean((pred-c)**2)
    ideal=.5-w*w/4
    mc=np.mean(((4/pi**2)*np.sign(np.cos(t))*np.sign(np.cos(p))-c)**2)
    assert abs(mse-ideal)<.004 and abs(mc-cl)<.004
    print(f'{v:.2f}  {eta:.2f}  {w:.5f}  {ideal:.7f}  {mse:.7f}  {mc:.7f}  {len(c)}')

def population():
    # Submodel p_m=(1+2m cos(t-p))/(2pi)^2.
    # A mixture of angles on 2D bounded support. Each pair has one hidden sign.
    # Generate exact correlated angles by inverting the CDF of t-p.
    print('10000-row streaming bounds for normalized population density')
    d=.1
    n=10000
    info=64/pi**4
    lower=1/(n*info/(1-2*d)+pi**2/d**2)
    print('Icl(0) upper',info,'worst risk lower',lower,'quantum upper',1/n)
    assert lower>1/n
    print('m    target from angles   quantum trial mean   classical trial mean')
    for m in [-.1,0.,.1]:
        ns=160000
        q=rng.uniform(-pi,pi,ns)
        diff=q.copy()
        for _ in range(6):
            diff-=(diff+2*m*np.sin(diff)-q)/(1+2*m*np.cos(diff))
        assert np.max(np.abs(diff+2*m*np.sin(diff)-q))<2.e-14
        t=rng.uniform(0,2*pi,ns)
        p=t-diff
        # The best binary partition at m=0 is a pair of aligned semicircles.
        c=np.cos(diff)
        ab=np.where(rng.random(ns)<(1+c)/2,1,-1)
        a0b0=np.sign(np.cos(t))*np.sign(np.cos(p))
        print('%+.2f    %+.7f    %+.7f    %+.7f'%(m,c.mean(),ab.mean(),a0b0.mean()/visibility))
        assert max(abs(c.mean()-m),abs(ab.mean()-m),abs(a0b0.mean()/visibility-m))<.012
    # Exact sufficient statistic for independent Bernoulli parities.
    # This classical comparator is calibrated to this parametric submodel alone.
    print('50000 repeated experiments, 10000 pairs each. m, empirical normalized MSE quantum, classical')
    for m in [0.,.05,.1]:
        est=lambda w:(2*rng.binomial(n,(1+w*m)/2,size=50000)/n-1)/w
        risk=lambda w:np.mean((est(w)-m)**2)
        a,b=risk(1.),risk(visibility)
        print(f'{m:.2f} {a:.9f} {b:.9f}')
        assert abs(a*n-(1-m*m))<.03 and abs(b*n-(1/visibility**2-m*m))<.045
if __name__=='__main__':
    exact()
    for n in [4,6,8,10,12]: exhaustive(n)
    print('Continuous optimal classical MSE, two sites and private query',cl,one)
    print('Relative reductions (%)',100*(1-.25/cl),100*(1-.25/one))
    print('Critical visibility, two sites and private query',visibility,sqrt(8)/pi)
    print('V eta effective exact noisy-MSE observed-MSE classical-MSE kept')
    for v,eta in [(1.,1.),(.98,.98),(.98,.95),(.95,.90)]:noisy_trials(v,eta)
    population()
