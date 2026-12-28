"""Numerical tests for the one-port comparisons. Every scheduled science slot counts."""
from itertools import product
import numpy as np
from math import sqrt,pi,exp,log
from setup_bench import settings,eta,ell,r,vI,vB,sI,sB,z,ref,g,Q,p0
from four import U,G,Gi,H,upper,lower,k,qfi_cap
def check_states(rng):
    # Covariances of commuting readouts from a positive Gaussian Wigner distribution.
    a,b,c,d=rng.normal(0,.5,(4,500000))
    h,j=np.cosh(r),np.sinh(r)
    n=rng.normal(0,.5,(4,len(a)))*sqrt(ell)
    q1,p1,q2,p2=h*a+j*c+n[0],h*b-j*d+n[1],h*c+j*a+n[2],h*d-j*b+n[3]
    V=np.cov([q1-q2,p1+p2]); W=np.var(sqrt(z)*a+n[0])
    print('Measured Bell covariance and independent scalar variance',V,W)
    assert np.max(abs(V-vB*np.eye(2)))<.0006 and abs(W-vI)<.0003
    # Check the scalar data simulator along random sensing axes.
    q=1/(16*eta**2)
    residual=[]; upper_trace=[]
    for _ in range(5000):
        zz=10**rng.uniform(-3,0)
        t=rng.uniform(0,pi)
        O=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        C=np.eye(2)+(O@np.diag([zz,1/zz])@O.T+ell*np.eye(2))/4
        d=(1-q/np.linalg.det(C))/np.diag(U@np.linalg.inv(C)@U.T)
        assert min(d)>=1
        for ratio,u in zip(d,U):
            R=C-ratio*np.outer(u,u)
            residual.append(abs(np.linalg.det(R)-q))
            assert np.linalg.eigvalsh(R)[0]>0
        upper_trace.append(.5*np.sum(np.exp(-k*k*(1-1/d))))
    print('Max determinant error, largest random trace bound, envelope',max(residual),max(upper_trace),2*qfi_cap())
    assert max(residual)<1e-9 and max(upper_trace)<=2*qfi_cap()
def sign_check(rng):
    t=8.4643; a=sqrt(17/(1+t*t)); c=.25
    m=5000; n=90000; d=t*(1-g)
    mu=p0*a*exp(-sI*t*t/2)*np.cos(c)*(exp(-d*d/2)-exp(-(2*t-d)**2/2))/2-exp(-(t-d)**2/2)
    kl=Q*log(Q/p0)+(1-Q)*log((1-Q)/(1-p0))
    fail=exp(-m*kl)+2*exp(-c*c*Q*m/(2*t*t*sI))+exp(-n*mu*mu/2)
    print('One-direction signed mean lower and failure upper',mu,fail)
    _,_,_,A,b=settings()
    scores=[]; missing=0
    for _ in range(40):
        S=rng.choice([-1,1])
        # The raw score only uses the zero offset. The gain controls serve as diagnostics.
        live=rng.random(2*m)<p0
        y0=b[0]+sqrt(sI)*rng.standard_normal(m)
        bh=live[:m]@y0/max(1,int(live[:m].sum()))
        controls=np.repeat(np.vstack((np.eye(2),-np.eye(2))),m//4,axis=0)*ref
        raw_gain=live[m:]*(controls@A[0]+b[0]+sqrt(sI)*rng.standard_normal(m))
        assert np.isfinite(raw_gain).all()
        X=rng.standard_normal((n,2))
        v=abs(X[:,0])
        X[:,0]=np.where(rng.random(n)<.5*(1+S*a*np.sin(t*v)),v,-v)
        flags=rng.random(n)<p0
        Y=X@A[0]+b[0]+sqrt(sI)*rng.standard_normal(n)
        scores.append(S*(flags@np.sin(t*(Y-bh)))/n)
        missing+=2*m+n-int(live.sum()+flags.sum())
    print('sign blocks correct, minimum signed score, missing/4M',sum(x>0 for x in scores),min(scores),missing)
    assert min(scores)>0
def pilot(rng,N,ind):
    # For scalar controls, spend two separately flagged exposures per vector.
    _,_,_,A,b=settings()
    s=sI if ind else sB
    m=N//(40 if ind else 20)
    columns=2 if ind else 1
    count=0
    def group(x,size):
        nonlocal count
        flags=rng.random((size,columns))<p0
        count+=int(flags.sum())
        live=flags.all(axis=1)
        y=live[:,None]*(A@x+b+rng.normal(0,sqrt(s),(size,2)))
        h=int(live.sum())
        return y.sum(axis=0)/max(h,1),y,h
    bh,Y,l=group(np.zeros(2),m)
    cov=(Y.T@Y-l*np.outer(bh,bh))/max(l-1,1)
    cols=[]
    for e in np.eye(2):
        cols.append((group(e*ref,m//4)[0]-group(-e*ref,m//4)[0])/(2*ref))
    u,a,vh=np.linalg.svd(np.array(cols).T-np.eye(2))
    Ah=np.eye(2)+(u*np.minimum(a,1-g))@vh
    assert 2*m*columns==N//10
    return np.linalg.inv(Ah),bh,cov,np.clip(count/(2*m*columns),p0,1),N//10-count
def metric_projection(raw,h=.03):
    if max(abs(raw))<=h:return raw
    best=np.inf
    for status in product([-1,0,1],repeat=4):
        s=np.array(status); fixed=s!=0; free=~fixed
        x=s*h
        if free.any():
            x[free]=raw[free]-np.linalg.solve(H[np.ix_(free,free)],H[np.ix_(free,fixed)]@(x-raw)[fixed])
        if max(abs(x))>h+1e-13:continue
        d=x-raw; val=d@H@d
        if val<best: best=val; sol=x
    return sol
def scores(rng,X,F,ind,N):
    _,_,_,A,b=settings()
    Ai,bh,cov,p,missing=pilot(rng,N,ind)
    W=k*U@Ai
    tau=np.diag(W@cov@W.T)
    Y=X@A.T+(b-bh)
    if ind:
        # Pick one of four axes before the displacement. One noisy real reading per use.
        raw=[]
        for i,(Y1,F1) in enumerate(zip(np.split(Y,4),np.split(F,4))):
            w=W[i]
            Z=Y1@w+rng.normal(0,sqrt(sI)*np.linalg.norm(w),len(Y1))
            raw.append(F1@np.sin(Z)/(len(F1)*p))
    else:
        Y+=rng.normal(0,sqrt(sB),Y.shape)
        raw=F@np.sin(Y@W.T)/(len(Y)*p)
    return metric_projection(Gi@(np.exp(.5*tau)*raw)),missing+len(F)-int(F.sum())
def experiment(rng,reps=48):
    N=10**6;n=N*9//10
    beta=np.array([.02,-.018,.014,.009])
    losses=[]; counts=[]
    for trial in range(reps):
        X=rng.normal(size=(n,2))
        prob=.5*(1+np.sin(k*X@U.T)@beta)
        X*=np.where(rng.random(n)<prob,1.,-1.)[:,None]
        F=rng.random(n)<p0
        row=[];miss=[]
        for ind in [False,True]:
            bh,lost=scores(rng,X,F,ind,N)
            e=bh-beta
            row.append(e@H@e);miss.append(lost)
            if trial==0:print('First run, independent?',ind,'estimated beta, missing',bh,lost)
        losses.append(row);counts.append(miss)
    print('Truth',beta,'runs per scheme',reps)
    print('Total slots per scheme, total missing (Bell, independent)',N*reps,np.sum(counts,axis=0))
    print('Empirical MISE at one density (Bell, independent)',np.mean(losses,axis=0))
    print('Monte Carlo SE',np.std(losses,axis=0,ddof=1)/sqrt(reps))
    print('Theoretical minimax upper vs lower',upper(N,.03),lower(N,.03))
    assert upper(N,.03)<lower(N,.03)
if __name__=='__main__':
    rng=np.random.default_rng(940214)
    check_states(rng)
    sign_check(rng)
    experiment(rng)
