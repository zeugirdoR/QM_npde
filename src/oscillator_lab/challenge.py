"""Blind two-density discrimination. All numbers printed here are model results."""
from risk import *
from apparatus import make_setup,pilot
from scipy.stats import binom
def challenge_bound(N,v):
    n,m0,mg=sizes(N)
    k=lower(N)[0]
    amp=sqrt(17/(1+k*k))
    z=amp**2*exp(-k*k/6)
    delta=z/(2*(1+sqrt(1-z)))
    classic=.5*(1+sqrt(-expm1(2*N*log1p(-delta))))
    c=.25
    d=2*(1-g)*k/g
    mu=p0*exp(-v*k*k/2)*np.cos(c)*amp/2*(exp(-d*d/2)-exp(-(2*k-d)**2/2))-exp(-.5*(k-d)**2)
    err=exp(-n*max(0,mu)**2/2)+2*exp(-c*c*q*m0/(2*v*k*k))+exp(-m0*kl)
    return classic,mu,err
def simulate():
    N=100000
    n,m0,mg=sizes(N)
    k=lower(N)[0]
    amp=sqrt(17/(1+k*k))
    cp,mu,err=challenge_bound(N,.118/1.8)
    print('Coherent ceiling, absolute signed mean floor, quantum error ceiling',cp,mu,err)
    print('Maximum coherent probability of >=38/40',binom.sf(37,40,cp))
    print('Lower bound on modeled probability of passing',binom.sf(37,40,1-err))
    assert binom.sf(37,40,cp)<3.75e-6 and err<.000071
    rng=np.random.default_rng(416997)
    setup=make_setup(.98)
    r,eta,s,A,b=setup
    ledger=[]
    for j in range(40):
        # The sign enters the source only. It is withheld from the decoder.
        sign=rng.choice([-1,1])
        H,mu0,V,phat,counts=pilot(rng,N,setup)
        X=rng.normal(size=(n,2))
        mag=abs(X[:,0])
        X[:,0]=np.where(rng.random(n)<.5*(1+sign*amp*np.sin(k*mag)),mag,-mag)
        F=rng.random(n)<p0
        Y=X@A.T+b+rng.normal(0,sqrt(s),(n,2))
        observed=np.mean(F*np.sin(k*((Y-mu0)@H[0])))
        guess=1 if observed>=0 else -1
        ledger.append((sign==guess,sign*observed,N-sum(counts)-F.sum()))
    score=np.array(ledger)
    print('Correct, number scheduled, total missing, smallest signed mean',int(score[:,0].sum()),40*N,int(score[:,2].sum()),score[:,1].min())
    assert len(ledger)==40 and score[:,0].sum()>=38
if __name__=='__main__': simulate()
