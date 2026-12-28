"""Reproduce an invariant loss comparison for the four-direction optical model.

Run with OPENBLAS_NUM_THREADS=1 python3 invariant_check.py
Requires NumPy and SciPy. All trials are simulated, none are postselected.
This is a statistical accuracy check, not a measurement of quantum computing speed.
The family is f_beta(x) = phi_2(x) (1 + s(x) @ beta), |beta_i| <= .03.
Here phi_2 is a standard Gaussian, s_j(x) = sin(4 u_j.x).
The direct estimator sees the classical training rows. The two optical strategies
encode a row by a displacement on a single signal port. If the source is accessible
only as a physical displacement, the direct strategy is not a permitted sensor.

Squared Hellinger H2(p,q) = 0.5*integral (sqrt(p)-sqrt(q))**2.
Write G=E_phi[s s^T]. For d=beta_hat-beta, differentiating sqrt(f) along the
line between beta and beta_hat and using Cauchy-Schwarz gives
    H2 <= d.T @ G @ d / (8*(1-(4*h)**2)).
In the derivative norm, averaging x and -x replaces 1/(1+s.t) by
1/(1-(s.t)**2). This holds when both endpoints lie in the parameter box.
Projecting an estimate onto this box in G distance cannot increase G error.
For direct observations E_f s = G beta and E_f ss^T = G by parity, giving
E[d.T @ G @ d] <= 4/n for the direct moment estimator.

For lower bounds, choose iid priors cos(pi*b/(2*h))**2/h and write S for
the joint data-prior score. U a = sqrt(phi)*s.T @ G**(-1/2) @ a is an
isometry into L2. For ANY estimated density q, integration by parts gives
 E <sqrt(q)-sqrt(f), U S> = 0.5 E tr[G**(-1/2) s s.T / sqrt(1+beta.s)]
                         >= 0.5 tr sqrt(G)
where on the right the expectation is under phi times the prior (Jensen).
Cauchy-Schwarz gives E H2 >= (tr sqrt(G))**2/(8 E||S||**2). The prior
contributes 4*pi**2/h**2. For either observation scheme the single-event
measurement law is affine in beta and bounded below by (1-4*h) times its
null law. Hence divide the null Fisher trace cap by (1-4*h). For the Bell
readout the null score for feature j is
 exp(-k*k*v/(2*(1+v))) * sin(k*u_j.Y/(1+v)).
The null Fisher trace is at most 2*exp(-k*k*v/(1+v)).
The independent squeezed trace cap and the charged calibration terms are
the single-port bounds in the previous optical comparison, now in G geometry.
An input state entangled with a reference is outside the independent class.
"""
from math import sqrt, exp, log, pi
from itertools import product
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

N = 1_000_000
n = 9*N//10
eta = .931
p0 = .99
g = sqrt(.90)
Q = .95
ell = 1/eta-1
E = 162/19
sB = (eta/19+1-eta)/2
sI = (eta*(sqrt(E+1)-sqrt(E))**2+1-eta)/4
vB = sB/eta
k, h = 4., .03
U = np.column_stack((np.cos(np.arange(4)*pi/4),np.sin(np.arange(4)*pi/4)))
G = (np.exp(-k*k*(1-U@U.T))-np.exp(-k*k*(1+U@U.T)))/2
Gi = np.linalg.inv(G)
conversion = 1/(8*(1-16*h*h))

def information_cap(cells=2048):
    """Maximize the four-axis single-probe envelope by interval upper bounds.

    In principal axes, C=I+(diag(z,1/z)+ell I)/4 is the averaged null
    covariance in sample units, q=1/(16*eta**2). Along score direction u a
    scalar Gaussian observation of u.X with added variance d_u-1 simulates
    the output by preparing a Gaussian with covariance C-d_u u u.T, where
    d_u=(1-q/det C)/(u.T inv(C) u). The new covariance has determinant q.
    The two principal values of 1-1/d_u are a and b. The four-angle sum
    of exp(-k*k*(1-1/d_u)) is maximal at alignment by the cosh series.
    Minimize a at the clipped stationary point, b at the right endpoint.
    Quantum Fisher information adds for fresh product inputs conditioned
    on each classical history. Joint readout cannot increase the bound.
    """
    c, q = 1+ell/4, 1/(16*eta**2)
    edges = np.linspace(0,1,cells+1)
    l = np.clip(ell/(4*c),edges[:-1],edges[1:])
    r = edges[1:]
    a = 1-1/(c+l/4-4*q*l/(1+4*c*l))
    b = 1-1/(c+.25/r-4*q/(4*c+r))
    return np.max((np.exp(-k*k*a/2)+np.exp(-k*k*b/2))**2/4)

def lower(trace0):
    info = N*trace0/(1-4*h)+4*pi**2/h**2
    return np.sqrt(np.linalg.eigvalsh(G)).sum()**2/(8*info)

def bell_upper():
    """Squared G error before Hellinger conversion. Use all calibration slots."""
    m0=mg=N//20
    j=g/(2-g)
    rad=2*k*(1-g)/g
    d=k*sqrt(2-sqrt(2))
    T=k*k*sB/g**2
    m=Q*m0-1
    J=exp(T*T/(m-2*T))
    # Bounds on uncorrected diagonal and off-diagonal sine moments.
    D=.5*(1+exp(-.5*(2*k*j)**2)+4*h*exp(-.5*(2*k*j-k)**2))
    O=exp(-.5*(j*d)**2)+4*h
    var=J*exp(T)*(D*np.trace(Gi)+O*(abs(Gi).sum()-np.trace(Gi)))/(n*p0**2)
    C=exp(-.5*(k*j)**2)+h*(1+3*exp(-.5*(d-rad)**2))/2
    dA=sqrt(8*sB/(Q*mg*25))
    db=sqrt(T/(Q*m0))
    dp=sqrt(p0*(1-p0)/(mg+m0))
    # Marginal RMS errors from gain, offset, live probability, noise covariance.
    terms=[4*h*exp(-.5)*k*dA/g,db*exp(-.5*(k*j)**2)+sqrt(3)*db*db*h,
           C*dp/p0,C*T/p0*sqrt(J/(m-2*T))]
    bias=4*np.linalg.eigvalsh(Gi)[-1]*sum(terms)**2
    kl=Q*log(Q/p0)+(1-Q)*log((1-Q)/(1-p0))
    bad=(exp(-m0*kl)+4*exp(-mg*kl/4))*16*h*h*np.linalg.eigvalsh(G)[-1]
    return conversion*(var+bias+bad)

def bounds():
    assert information_cap() < .189
    pair, ind = bell_upper(), lower(2*.189)
    direct, bell = conversion*4/N,lower(2*exp(-k*k*vB/(1+vB)))
    print('Sensing H^2 upper for pair, lower for independent, guaranteed fractional gap')
    print(pair,ind,1-pair/ind)
    print('Classical rows H^2 upper for direct, lower for any fixed Bell decoder, gap')
    print(direct,bell,1-direct/bell)
    print('Direct using just the science rows, upper and fractional gap',conversion*4/n,1-conversion*4/n/bell)
    assert direct < conversion*4/n < bell < pair < ind

def project(raw):
    """Exact metric projection by enumeration of faces of a four-dimensional box."""
    if max(abs(raw))<=h:
        return raw
    best=np.inf
    for state in product([-1,0,1],repeat=4):
        state=np.asarray(state)
        fixed=state!=0
        free=~fixed
        x=state*h
        if free.any():
            x[free]=raw[free]-np.linalg.solve(G[np.ix_(free,free)],
                                              G[np.ix_(free,fixed)]@(x-raw)[fixed])
        if max(abs(x))>h+1e-13:
            continue
        d=x-raw
        if d@G@d<best:
            best=d@G@d
            result=x
    return result

angle=.006
A=sqrt(eta)*np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
b=np.array([.011,-.014])
assert np.linalg.norm(A-np.eye(2),2)<=1-g

def pilot(rng,ind):
    count=0
    m=N//(40 if ind else 20)
    def group(x,size):
        nonlocal count
        flags=rng.random((size,2 if ind else 1))<p0
        count+=int(flags.sum())
        live=flags.all(axis=1)
        y=live[:,None]*(A@x+b+rng.normal(0,sqrt(sI if ind else sB),(size,2)))
        return y.sum(axis=0)/max(int(live.sum()),1),y,int(live.sum())
    bh,Y,a=group(np.zeros(2),m)
    cov=(Y.T@Y-a*np.outer(bh,bh))/max(a-1,1)
    cols=[(group(e*5,m//4)[0]-group(-e*5,m//4)[0])/10 for e in np.eye(2)]
    u,t,vh=np.linalg.svd(np.array(cols).T-np.eye(2))
    Ah=np.eye(2)+(u*np.minimum(t,1-g))@vh
    return np.linalg.inv(Ah),bh,cov,np.clip(count/(N-n),p0,1)

def optical(rng,X,F,ind):
    Ai,bh,cov,p=pilot(rng,ind)
    W=k*U@Ai
    tau=np.diag(W@cov@W.T)
    Y=X@A.T+(b-bh)
    if ind:
        raw=[]
        for w,y,f in zip(W,np.split(Y,4),np.split(F,4)):
            z=y@w+rng.normal(0,sqrt(sI)*np.linalg.norm(w),len(y))
            raw.append(f@np.sin(z)/(len(f)*p))
    else:
        Y+=rng.normal(0,sqrt(sB),Y.shape)
        raw=F@np.sin(Y@W.T)/(len(Y)*p)
    return project(Gi@(np.exp(.5*tau)*raw))

def run(reps=48):
    """One fixed density, common training rows for all methods, shared science flags."""
    rng=np.random.default_rng(22122026)
    beta=np.array([.020,-.018,.014,.009])
    estimates=[]
    for _ in range(reps):
        X=rng.normal(size=(n,2))
        features=np.sin(X@(k*U).T)
        signs=np.where(rng.random(n)<.5*(1+features@beta),1.,-1.)
        X*=signs[:,None]
        # The direct estimator recomputes its features from X. No latent labels are used.
        direct=project(Gi@np.sin(X@(k*U).T).mean(axis=0))
        F=rng.random(n)<p0
        estimates.append([direct,optical(rng,X,F,False),optical(rng,X,F,True)])
    hats=np.array(estimates)
    errors=hats-beta
    gram_error=np.einsum('...i,ij,...j->...',errors,G,errors)
    # Integrate w.r.t. the common known base Gaussian, using two Sobol scrambles.
    # These are just integration points, not extra training data.
    def evaluate(seed):
        pts=ndtri(qmc.Sobol(2,scramble=True,seed=seed).random_base2(17))
        S=np.sin(pts@(k*U).T)
        f=1+S@beta
        stats=[]
        for bhat in hats.reshape(-1,4):
            diff=S@(bhat-beta)
            h2=.5*np.mean((diff/(np.sqrt(f)+np.sqrt(f+diff)))**2)
            tv=.5*np.mean(abs(diff))
            stats.append([h2,tv])
        return np.array(stats).reshape(reps,3,2)
    x,y=evaluate(1321),evaluate(4351)
    stat=(x+y)/2
    assert (stat[:,:,0]<=conversion*gram_error*1.0005).all()
    assert (stat[:,:,0]<=stat[:,:,1]).all()
    assert (stat[:,:,1]**2<=2*stat[:,:,0]).all()
    print('Mean absolute discrepancy between integration repeats (H2, TV)',abs(x-y).mean(axis=(0,1)))
    print('Runs per method',reps,'actual training rows per run',n)
    print('Means and SE over training repetitions, columns H2 and TV')
    for i,name in enumerate(['direct classical','Bell encoding','independent cycle']):
        print(name,stat[:,i].mean(0),stat[:,i].std(0,ddof=1)/sqrt(reps))
    print('Paired mean and SE for Bell minus direct')
    gap=stat[:,1]-stat[:,0]
    print(gap.mean(0),gap.std(0,ddof=1)/sqrt(reps))

if __name__=='__main__':
    bounds()
    run()
