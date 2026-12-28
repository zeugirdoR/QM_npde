"""Independent null decomposition, finite binomial phase currents and dense checks."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[name]='1'
import sys,json,math
from itertools import product
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.stats import binom

@lru_cache(None)
def law(n,tau,mu=0.):
    k=np.arange(n+1)
    p=binom.pmf(k,n,(1+mu)/2)
    if mu==0.:p=(p+p[::-1])/2
    p=p/p.sum()
    v=(2*k-n)/math.sqrt(n)
    return v/np.sqrt(tau**2+v*v),p

def folds(n):return [n//3+(r<n%3) for r in range(3)]
def moment(n,tau,mu=0.):
    x,p=law(n,tau,mu)
    return np.array([p@x,p@(x*x),p@(x**4)])

def scores(u,nu):
    a,b,c=u
    f=(a*b+b*c+c*a)/3
    raw=a*b*c*(a+b+c)/3
    part=(nu[2]*a*b+nu[1]*b*c+nu[0]*c*a)/3
    t=(a*b*(c*c-nu[2])+b*c*(a*a-nu[0])+c*a*(b*b-nu[1]))/3
    return f,t,part,raw

def theory(n,tau,mu=0.):
    m=np.array([moment(h,tau,mu) for h in folds(n)])
    nu=np.array([moment(h,tau)[1] for h in folds(n)])
    ix=np.arange(3)
    w=nu[(ix-1)%3]*nu[(ix+1)%3]
    mean_f=(m[:,0]*np.roll(m[:,0],1)).mean()
    mean_t=np.mean(m[(ix-1)%3,0]*m[(ix+1)%3,0]*(m[:,1]-nu))
    ans=dict(n=n,tau=tau,mu=mu,mean_f=float(mean_f),mean_t=float(mean_t))
    if not mu:
        ans.update(nu=nu.tolist(),var_f=w.sum()/9,var_t=w@(m[:,2]-nu*nu)/9,var_part=w@(nu*nu)/9)
    return ans

def gauss(x,p,k):
    # Gaussian rule for this discrete measure via orthogonalized multiplication by x.
    if k>=len(x):return x,p
    v=np.empty((k,len(x)))
    v[0]=np.sqrt(p)
    for j in range(1,k):
        y=x*v[j-1]
        for _ in range(2):y-=(v[:j]@y)@v[:j]
        v[j]=y/np.linalg.norm(y)
    A=(v*x)@v.T
    q,U=np.linalg.eigh((A+A.T)*.5)
    return q,U[0]**2

@lru_cache(None)
def quadrature(h,tau,k):
    return gauss(*law(h,tau),k)

def arrays(n,tau,k,mu=0.):
    laws=[quadrature(h,tau,k) if mu==0. else law(h,tau,mu) for h in folds(n)]
    grid=np.ix_(*(r[0] for r in laws))
    pr=np.ix_(*(r[1] for r in laws))
    nu=np.array([moment(h,tau)[1] for h in folds(n)])
    return grid,pr[0]*pr[1]*pr[2],scores(grid,nu),[r[1] for r in laws]

def rms(n,tau,lam,k=36):
    _,p,(f,t,part,raw),_=arrays(n,tau,k)
    a=p*(1-f*f);c=a.sum()
    out=[]
    for r in (t,raw,f):
        b=np.sum(a*np.exp((2j*lam)*r))
        out.append(float(np.sqrt(max(0.,(c*c-abs(b)**2)*.5))))
    return np.array(out)
def direct_pair(n,tau,lam):
    _,p,(f,t,part,raw),_=arrays(n,tau,1000)
    a=(1-f.ravel()**2)**.5
    out=[]
    for r in (t,raw,f):
        v=r.ravel()
        D=np.outer(a,a)*np.sin(lam*(v[:,None]-v[None,:]))
        out.append(np.sqrt(p.ravel()@(D*D)@p.ravel()))
    return np.array(out)

def validate():
    errors={k:0. for k in ['decompose','conditional','moment','null_current','fixed_sign','gauss','dense','charge']}
    def update(k,u):errors[k]=max(errors[k],float(np.max(np.abs(u))))
    rng=np.random.default_rng(29159160)
    for tau in (.5,1.,2.5):
        for n in (9,11,23):
            u,p,(f,t,part,raw),pr=arrays(n,tau,1000)
            nu=theory(n,tau)['nu']
            r=theory(n,tau)
            update('decompose',raw-part-t)
            for a in range(3):update('conditional',np.tensordot(pr[a],t,axes=(0,a)))
            update('moment',[np.sum(p*f*t),np.sum(p*t*part),np.sum(p*t*t)-r['var_t'],
                             np.sum(p*f*f)-r['var_f'],np.sum(p*part*part)-r['var_part']])
            update('fixed_sign',scores([-v for v in u],nu)[1]-t)
            for mu in (-.2,.1,.45):
                _,p,(f,t,_,_),_=arrays(n,tau,1000,mu)
                r=theory(n,tau,mu)
                update('moment',[np.sum(p*f)-r['mean_f'],np.sum(p*t)-r['mean_t']])
        for n in (9,11):update('null_current',direct_pair(n,tau,2.25)-rms(n,tau,2.25))
        for n in (256,4096,65536):
            update('gauss',rms(n,tau,2.25,36)-rms(n,tau,2.25,48))
            if n==256:update('gauss',rms(n,tau,2.25,36)-rms(n,tau,2.25,1000))
    X=np.array([[0,1],[1,0]])
    Y=np.array([[0,-1j],[1j,0]])
    Z=np.diag([1.,-1.])
    Zi=np.kron(Z,np.eye(2))
    Q=Zi+np.kron(np.eye(2),Z)
    for _ in range(200):
        g,d,lam=rng.uniform(-1.,1.),rng.uniform(-1.,1.),rng.uniform(-3.,3.)
        H=.5*(g*(np.kron(X,X)+np.kron(Y,Y))+d*np.kron(Z,Z))
        D,B=np.linalg.eigh(H);U=(B*np.exp(-1j*D))@B.conj().T
        f,t,_,_=scores(rng.uniform(-1.,1.,size=(3,2)),theory(256,1.)['nu'])
        h=np.arccos(f)*.5
        psi=np.array([np.cos(h),np.exp(1j*lam*t)*np.sin(h)]).T
        state=U@np.kron(*psi)
        direct=np.vdot(state,Zi@state).real
        c,s=np.cos(g),np.sin(g)
        expected=c*c*f[0]+s*s*f[1]+s*c*np.sqrt((1-f*f).prod())*np.sin(lam*(t[0]-t[1]))
        update('dense',direct-expected)
        update('charge',U.conj().T@Q@U-Q)
    assert max(errors.values())<3.e-12,errors
    return errors

def study():
    errors=validate()
    rows=[];signal=[]
    for n,tau in product((256,4096,65536),(.5,1.,2.5)):
        r=theory(n,tau);lam=2.25
        response=rms(n,tau,lam)
        nu=np.array(r['nu'])
        span=4/3 if np.max(nu)<=.5 else 2*np.maximum(1-nu,nu).mean()
        assert lam*span<math.pi
        for g in [.12,.35]:
            t,raw,f=abs(np.sin(g)*np.cos(g))*response
            rows.append(dict(**r,g=g,lam=lam,rms_t=t,rms_raw=raw,rms_f=f,max_phase_difference=lam*span))
        if tau==1.:
            for z in (.125,.25,.5,1.,2.):
                v=theory(n,tau,z/np.sqrt(n/3.))
                signal.append(dict(**v,standardized=z))
    return dict(checks=errors,rows=rows,signal=signal)
if __name__=='__main__':
    fn=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:res=json.loads(fn.read_text())
    else:
        res=study()
        if '--save' in sys.argv:fn.write_text(json.dumps(res,indent=2)+'\n')
        elif fn.exists():
            old=json.loads(fn.read_text())
            for key in ('rows','signal'):
                for a,b in zip(res[key],old[key],strict=True):
                    for k in a:assert np.max(np.abs(np.array(a[k])-b[k]))<1.e-10
    print(res['checks'])
    for r in res['rows']:
        if r['tau']==1.:print(r)
    for r in res['signal']:
        if r['n']==4096:print(r)
