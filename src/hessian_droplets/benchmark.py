"""Controlled pointwise comparison with a separate simulation calibration set.
Hyperparameters are tuned using known truth on calibration maps only.
Test rows never participate in tuning. No hardware speedup is simulated.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from metric_droplet import hessian,metric,constant

N=4096
CAL=128
TEST=512
B=(.35,.5,.7,1.,1.4)
RAD=np.geomspace(.12,1.6,20)
S=8192
# Rotation makes the evidence off diagonal. Four components are related by
# 90-degree rotations so the full distribution has isotropic covariance.
ang=.47
rot=np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
Q=np.array([np.linalg.matrix_power([[0.,1.],[-1.,0.]],k)@rot for k in range(4)])
means=np.array([4.,0.])@Q
# Covariance is diag(1/16,1) in the local radial/tangential frame.
prec=Q.transpose(0,2,1)@np.diag([16.,1.])@Q

def target(case):
    if case=='round':
        return np.zeros(2),1/(2*np.pi),-np.eye(2)/(2*np.pi)
    z=np.array([4. if case=='peak' else 4.375,0])@rot
    v=z-means
    a=np.einsum('ki,kij->kj',v,prec)
    pdf=np.exp(-.5*(a*v).sum(axis=1))/(2*np.pi)
    H=np.sum(pdf[:,None,None]*(a[:,:,None]*a[:,None,:]-prec),axis=0)
    return z,pdf.sum(),H

def sample(rng,case):
    u=rng.normal(size=(N,2))
    if case=='round': return u
    k=rng.integers(4,size=N)
    return np.einsum('ni,nij->nj',u*[.25,1],Q[k])+means[k]

def scores(X,z,G,h,shots,rng):
    v=X-z
    r2=np.einsum('ni,ij,nj->n',v,G,v)
    a=np.mean(np.maximum(0.,1-r2[:,None]/h**2)**2,axis=0)
    if shots: a=rng.binomial(shots,np.clip(a,0,1))/shots
    return constant(2)*a/h**2

def fit_cov(x):
    if len(x)<4: return np.eye(2)
    return metric(np.linalg.inv(np.cov(x.T)+1.e-10*np.eye(2)))

def run(case):
    z,truth,H=target(case)
    oracle=metric(H,cap=None)
    print('\n',case,' f=%.7f'%truth,'  H/f eigenvalues',np.linalg.eigvalsh(H)/truth,flush=True)
    # A shared calibration ensemble for tuning and an independent test ensemble.
    # For each learned pilot both halves are used in turn, without reducing n.
    methods=['sphere','global covariance','true H','local covariance','pilot H',
             'sphere shots','pilot H shots']
    params={key:[(b,h) for b in (B if key.startswith(('local','pilot')) else (0.,))
                 for h in RAD] for key in methods}
    for stage,reps in enumerate([CAL,TEST]):
        rng=np.random.default_rng(8420+stage)
        shot_rng=np.random.default_rng(2202+stage)
        errs={k:[] for k in methods}
        for r in range(reps):
            X=sample(rng,case)
            for name in methods:
                out=[]
                for b in dict.fromkeys(u for u,h in params[name]):
                    grid=np.array([h for u,h in params[name] if u==b])
                    if name.startswith(('local','pilot')):
                        pred=0.
                        for A,D in [(X[:N//2],X[N//2:]),(X[N//2:],X[:N//2])]:
                            if name=='local covariance':
                                G=fit_cov(A[np.sum((A-z)**2,axis=1)<b*b])
                            else:
                                G=metric(hessian(A,z,b,shots=S if name.endswith('shots') else None,
                                                 seed=shot_rng))
                            pred=pred+.5*scores(D,z,G,grid,S if name.endswith('shots') else None,shot_rng)
                    else:
                        G=oracle if name=='true H' else fit_cov(X) if name=='global covariance' else np.eye(2)
                        pred=scores(X,z,G,grid,6*S if name.endswith('shots') else None,shot_rng)
                    out.extend(pred)
                errs[name].append((np.array(out)-truth)**2)
        if stage==0:
            for name in methods:
                params[name]=[params[name][np.argmin(np.mean(errs[name],axis=0))]]
        else:
            for name in methods:
                base='sphere shots' if name.endswith('shots') else 'sphere'
                a=np.ravel(errs[name])
                ref=np.ravel(errs[base])
                rel=a.mean()/ref.mean()
                se=(a-rel*ref).std(ddof=1)/np.sqrt(reps)/ref.mean()
                print('%-19s b %.2f h %.4f   MSE %.7g   ratio %.4f   paired SE %.4f'%(
                    name,*params[name][0],a.mean(),rel,se),flush=True)
if __name__=='__main__':
    for s in ('peak','mixed','round'): run(s)
