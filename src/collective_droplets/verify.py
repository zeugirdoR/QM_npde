"""Verify simultaneous feedback, including the positivity boundary and an independent ODE."""
from math import sqrt
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import nnls
from roots import Grid
from study import data
from collective import feedback,model,objective,optimum,unit

def generator(psi,t,B,coupling=1):
    # Direct dense construction of -i H / hbar via all unordered pairs.
    g=B.grid
    _,s=objective(psi,t,B)
    s=np.where((psi<=0)&(s<0),0.,s)
    Q=np.zeros((g.M,g.M));power=0.
    for i in range(g.M):
        for j in range(i):
            a=s[i]*psi[j]-s[j]*psi[i]
            w=1+coupling*g.M/g.m*((i^j).bit_count()==1)
            Q[i,j]=w*a;Q[j,i]=-w*a;power+=w*a*a
    return Q,power

def dense_demo():
    g=Grid(2,2)
    counts=np.array([80,130,55,25,95,300,50,90,60,55,150,200,75,55,85,125])
    t,B=model(g,counts,('reflect',.5,.125))
    p0=unit(np.ones(g.M))
    optimum_amp,_,_=optimum(t,B)
    def fun(time,psi):return generator(psi,t,B)[0]@psi
    sol=solve_ivp(fun,(0,15.),p0,method='DOP853',t_eval=np.linspace(0,15,301),rtol=1.e-11,atol=1.e-13)
    assert sol.success and sol.y.min()>0
    Q,d=generator(p0,t,B);Q1=generator(sol.y[:,6],t,B)[0]
    H=1j*Q;assert np.max(abs(H-H.conj().T))<1.e-13
    dx=feedback(p0,t,B)
    modes=B.forward(2*p0*dx).ravel()
    print('Nonconstant density modes with initial speed above 1e-10',sum(abs(modes[1:])>1.e-10),'of',g.M-1)
    assert np.count_nonzero(abs(modes[1:])>1.e-10)>=10 and abs(modes[0])<1.e-12
    assert np.linalg.norm(dx-Q@p0)<1.e-13
    _,grad=objective(p0,t,B)
    assert abs(d-dx@grad)<1.e-13
    h=1.e-5
    slope=(objective(expm(h*Q)@p0,t,B)[0]-objective(expm(-h*Q)@p0,t,B)[0])/(2*h)
    assert abs(slope-d)<1.e-9
    A=np.array([objective(p,t,B)[0] for p in sol.y.T])
    err=np.linalg.norm(sol.y[:,-1]-optimum_amp)
    drift=np.max(abs(np.linalg.norm(sol.y,axis=0)-1))
    comm=np.linalg.norm(Q@Q1-Q1@Q)
    active=int(np.sum(abs(np.triu(Q,1))>1.e-12))
    print('16-cell dense independent integration')
    print('Active initial pairs, rank, commutator norm',active,np.linalg.matrix_rank(Q,tol=1.e-10),comm)
    print('Initial derivative, finite difference, initial and final objective',d,slope,A[0],A[-1])
    print('Endpoint amplitude L2 error, norm drift, minimum sampled increment',err,drift,np.diff(A).min())
    assert err<1.e-8 and drift<1.e-9 and np.diff(A).min()>-1.e-10 and comm>.01
    assert np.linalg.matrix_rank(Q,tol=1.e-10)>2
    # A different trajectory with the same endpoint when all pair weights equal one.
    alt=solve_ivp(lambda u,v:feedback(v,t,B,0),(0.,30.),p0,method='DOP853',rtol=1.e-11,atol=1.e-13,t_eval=[.3,30])
    print('At time 0.3, L2 difference between paths',np.linalg.norm(sol.y[:,6]-alt.y[:,0]),
        'uniform-weight endpoint error',np.linalg.norm(alt.y[:,-1]-optimum_amp))
    assert np.linalg.norm(alt.y[:,-1]-optimum_amp)<1.e-8
    # Compare full and zero-coupling dynamics in the original cell space.
    return sol.t,sol.y.T,A

def cone_test():
    rng=np.random.default_rng(494072)
    errors=[];contacts=0;boundary=[]
    for i in range(100):
        g=Grid(2,2)
        counts=rng.poisson(np.exp(rng.uniform(-3,4,size=g.M)))
        t,B=model(g,counts,('cosine' if i%2 else 'fourier',.05,2.))
        p,_,res=optimum(t,B)
        dense=np.column_stack([B.B(e) for e in np.eye(g.M)])
        C=np.linalg.cholesky(dense).T
        ref=unit(nnls(C,np.linalg.solve(C.T,t))[0])
        errors.append(np.linalg.norm(ref-p))
        contacts+=int(ref.min()==0)
        a=rng.uniform(size=g.M);a[::3]=0;a=unit(a)
        Q,d=generator(a,t,B)
        vel=feedback(a,t,B)
        assert np.linalg.norm(Q@a-vel)<1.e-11
        assert vel[a==0].min()>=-1.e-12 and abs(vel@a)<1.e-11
        boundary.append(abs(objective(a,t,B)[1]@vel-d))
    print('100 independent NNLS checks, contacts, max L2 error, boundary identity error',contacts,max(errors),max(boundary))
    assert contacts>0 and max(errors)<1.e-8 and max(boundary)<1.e-10

def integrate(g,t,B):
    # First order integration on the sphere with a simultaneous tangent update.
    # This numerical projection at finite step size is not a quantum gate.
    x=np.full(g.M,1/sqrt(g.M))
    a=objective(x,t,B)[0];h=.12
    for k in range(25000):
        v=feedback(x,t,B)
        if np.linalg.norm(v)<3.e-9:break
        h=min(h*1.12,.5)
        while True:
            trial=unit(np.maximum(x+h*v,0.))
            b=objective(trial,t,B)[0]
            if b>=a-3.e-16 or h<1.e-9:break
            h*=.5
        x=trial;a=b
        if np.linalg.norm(h*v)<1.e-12:break
    return x,k+1
def trial_tests():
    rows=json.loads(Path('trials.json').read_text());seen=set()
    for r in rows:
        if r['cohort']=='prior':continue
        spec=r['law'],r['N']
        if spec in seen:continue
        seen.add(spec)
        g=Grid(r['d'],r['bits']);X=data(r['law'],g,r['N'],r['seed'])
        key=r['scores']['collective']['rule']
        if key[0]=='uniform':
            print('Zero-time fit',spec);continue
        t,B=model(g,g.counts(X),key)
        ref,_,_=optimum(t,B)
        x,it=integrate(g,t,B)
        err=np.linalg.norm(x-ref)
        print('First fresh fit',spec,'iterations',it,'endpoint L2 error',err,'zeros',sum(ref==0),flush=True)
        assert err<3.e-6
    assert len(seen)==12

if __name__=='__main__':
    dense_demo();cone_test();trial_tests()
