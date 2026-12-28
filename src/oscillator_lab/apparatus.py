"""Calibrate a synthetic Bell receiver and test it on all scheduled slots.
Array simulations use exact Gaussian homodyne marginal laws. No quantum hardware.
"""
from risk import *
from scipy.special import jv
from scipy.integrate import quad

def chi_b(t):
    z=sqrt(8)*t
    denom=np.where(z==0,1,z**3)
    return np.where(z==0,1.,48*jv(3,z)/denom)
def droplet_checks():
    R0=sqrt(8); c=3/(8*pi)
    integ=lambda f:quad(lambda r:2*pi*r*f(r),0,R0)[0]
    dens=lambda r:c*(1-r*r/8)**2
    grad=lambda r:-c*r*(1-r*r/8)/2
    vals=integ(dens),integ(lambda r:r*r*dens(r)),integ(lambda r:grad(r)**2)
    assert np.allclose(vals,[1,2,.75*G])
    err=max(abs(integ(lambda r:dens(r)*jv(0,r*t))-chi_b(t)) for t in np.linspace(0,16,45))
    assert err<1e-10
    print('Droplet mass, second moment, gradient energy, max Bessel error',vals,err)
def make_setup(T=.98):
    g0=.95
    Q0=.1
    z=(Q0-(1-g0))/g0
    eta=T*g0
    r=-.5*log(z)
    s=.5*(eta*z+(1-eta))
    angle=.006
    A=sqrt(eta)*np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    offset=np.array([.011,-.014])
    assert np.linalg.norm(A-np.eye(2),2)<1-g
    return r,eta,s,A,offset
def physics(rng):
    r,eta,s,A,b=make_setup()
    print('Illustrative pure source r, photons/pair, total transmission, detector variance, input variance',r,2*np.sinh(r)**2,eta,s,s/eta)
    # Wigner variables exactly simulate the commuting quadratures of a Gaussian state.
    x=rng.normal(0,.5,(4,500000))
    u=rng.normal(0,.5,x.shape)
    q1,p1,q2,p2=x
    c,h=np.cosh(r),np.sinh(r)
    E=np.array([c*q1+h*q2,c*p1-h*p2,c*q2+h*q1,c*p2-h*p1])
    H=sqrt(eta)*E+sqrt(1-eta)*u
    Y=np.vstack([H[0]-H[2],H[1]+H[3]])
    measured=np.cov(Y)
    print('Simulated Bell-output covariance',measured)
    assert np.max(abs(measured-np.eye(2)*s))<.0007
    # Independent likelihood integration for the classical simulation.
    k,c0=lower(10**6); a=sqrt(17/(k*k+1))
    def phi(x,v):return np.exp(-x*x/(2*v))/sqrt(2*pi*v)
    errors=[]
    for t in np.linspace(-3,3,19):
        h=lambda x:phi(x,1)*phi(t-x,.2)*(1+a*np.sin(k*x))
        pred=phi(t,1.2)*(1+a*exp(-k*k/12)*np.sin(5*k*t/6))
        errors.append(abs(quad(h,-12,12,epsabs=1e-13,epsrel=1e-13)[0]-pred))
    print('Max error of coherent-output likelihood reduction',max(errors))
    assert max(errors)<1e-10
def pilot(rng,N,setup):
    r,eta,s,A,b=setup
    n,m0,mg=sizes(N)
    def group(m,x):
        flags=rng.random(m)<p0
        data=flags[:,None]*(b+A@x+rng.normal(0,sqrt(s),(m,2)))
        count=int(flags.sum())
        return count,data.sum(axis=0)/max(1,count),data
    nh,bhat,zero=group(m0,np.zeros(2))
    cov=(zero.T@zero-nh*np.outer(bhat,bhat))/max(nh-1,1)
    counts=[nh]
    cols=[]
    for e in np.eye(2):
        np_,plus,_=group(mg//4,ref*e)
        nm,minus,_=group(mg//4,-ref*e)
        counts.extend([np_,nm])
        cols.append((plus-minus)/(2*ref))
    phat=np.clip(sum(counts)/(mg+m0),p0,1.)
    u,a,vh=np.linalg.svd(np.array(cols).T-np.eye(2))
    Ahat=np.eye(2)+(u*np.minimum(a,1-g))@vh
    return np.linalg.inv(Ahat),bhat,cov,phat,counts
def truth(u,k,a):
    # E exp(i t.X) for g(X)(1+a sin(k X_1)).
    gauss=lambda s:np.exp(-.5*((u[...,0]+s)**2+u[...,1]**2))
    return gauss(0)+a*(gauss(k)-gauss(-k))/(2j)
def run(rng):
    N=10**6
    n,m0,mg=sizes(N)
    T=.98
    setup=make_setup(T)
    r,eta,s,A,b=setup
    v=s/.9
    K=design(N,v)[0]
    k,lo=lower(N)
    amp=sqrt(17/(k*k+1))
    # Empirical all-window run, including raw control samples.
    H,mu,V,p,counts=pilot(rng,N,setup)
    source=rng.normal(size=(n,2))
    mag=abs(source[:,0])
    source[:,0]=np.where(rng.random(n)<.5*(1+amp*np.sin(k*mag)),mag,-mag)
    flags=rng.random(n)<p0
    detector=source@A.T+b+rng.normal(0,sqrt(s),(n,2))
    obs=(detector-mu)@H.T
    print('Controls by group',counts,'controls missing',N-n-sum(counts))
    print('Science live, missing, total scheduled',flags.sum(),n-flags.sum(),sum(counts)+(N-n-sum(counts))+len(flags))
    assert len(flags)+m0+mg==N
    print('Empirical deconvolution checks with fixed denominator n times pilot p')
    print('r     abs transfer error to ideal tapered mean, unconditional score SE ceiling')
    for t in np.array([[0,0],[1,0],[0,1],[3,1],[k,0],[11,0]]):
        rad=np.linalg.norm(t)
        w=max(0,1-rad/K)
        tau=t@H@V@H.T@t
        raw=w*np.exp(.5*tau)*(flags@np.exp(1j*(obs@t)))/(n*p)+(1-w)*chi_b(rad)
        ideal=w*truth(t,k,amp)+(1-w)*chi_b(rad)
        print(f'{rad:5.2f} {abs(raw-ideal):.7f} {w*np.exp(.5*tau)/(p*sqrt(n)):.7f}')
    # Conditional expected raw integrated error in the Fourier plane. Integrate over
    # science randomness exactly, then draw independent controls for each repeat.
    xx,weights=leggauss(70)
    radius=(xx+1)*K/2
    th=np.arange(112)*2*pi/112
    t=radius[:,None,None]*np.stack([np.cos(th),np.sin(th)],-1)
    w=1-radius[:,None]/K
    base=chi_b(radius)[:,None]
    tar=truth(t,k,amp)
    norm2=G*(1+.5*amp**2*(1-exp(-k*k)))
    def integral(Z):
        return (weights*radius*K/(4*pi))@Z.mean(axis=1)
    tail=norm2-integral(abs(tar)**2)
    assert tail>=-1e-12
    estimates=[]
    for _ in range(160):
        H,mu,V,p,_=pilot(rng,N,setup)
        u=t@H
        deconv=np.exp(.5*np.sum((u@V)*u,axis=-1))
        ideal=np.exp(1j*(u@(b-mu))-.5*s*(u*u).sum(axis=-1))*truth(u@A,k,amp)
        mean=(1-w)*base+w*deconv*ideal*p0/p
        variance=w**2*deconv**2*(p0-p0**2*abs(ideal)**2)/(p*p*n)
        estimates.append(integral(abs(mean-tar)**2+variance)+tail)
    print('160 conditional risks, mean, Monte Carlo SE over pilots',np.mean(estimates),np.std(estimates,ddof=1)/sqrt(len(estimates)))
    print('Worst case upper, coherent lower',upper(N,v,K,cells=8192),lo)
    assert np.mean(estimates)<upper(N,v,K,cells=8192)
if __name__=='__main__':
    rng=np.random.default_rng(221228)
    droplet_checks()
    physics(rng)
    run(rng)
