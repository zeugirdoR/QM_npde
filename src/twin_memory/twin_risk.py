"""Independent ensemble calculation of persistent memory, weak-drive limits and finite risk."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from functools import lru_cache
from itertools import combinations
from math import pi,cos,sin,comb
from pathlib import Path
import sys,json,numpy as np

@lru_cache(None)
def exchange(w,gamma):
    N=2**w
    U=np.eye(N,dtype=complex)
    for parity in (0,1):
        for i in range(parity,w-1,2):
            for m in range(N):
                z=(m>>i)&3
                if z==3:U[m]*=np.exp(1j*gamma)
                if z==2:
                    n=m^(3<<i)
                    U[[m,n]]=np.array([[cos(gamma),-sin(gamma)],[sin(gamma),cos(gamma)]])@U[[m,n]]
    e=1<<np.arange(w)
    return U,U[np.ix_(e,e)].real,((np.arange(N)[:,None]&e)>0)*1.
def ry(v):
    V=np.ones((1,1))
    for angle in v:
        c,s=cos(angle/2),sin(angle/2)
        V=np.kron([[c,-s],[s,c]],V)
    return V
def probs(x,b,gamma,L,s,mode):
    """The input b is the actual pulse, whether or not basis-compensated."""
    w=len(x);U,R,occ=exchange(w,gamma)
    A,B=ry(x/L),ry(s*b/L)
    rho=np.zeros_like(U);rho[0,0]=1.
    for i in range(L):
        for k,G in enumerate((A,U,B,U.conj().T)):
            rho=G@rho@G.conj().T
            if mode=='deph' or (mode=='cut' and k==3 and i<L-1) or (mode=='bridge' and k==1):
                rho=np.diag(np.diag(rho))
    p=rho.diagonal().real
    assert abs(sum(p)-1)<1e-10 and min(p)>-1e-12
    return np.clip(p@occ,0,1)
def arms(x,b,gamma,L,mode):
    return np.array([probs(x,b,gamma,L,s,mode) for s in [1,-1]])
def analytic0(x,b,L,s,mode):
    a=x/L;t=s*b/L
    C={'coh':np.cos(x+s*b),'cut':np.cos(a+t)**L,'bridge':np.cos(a)*np.cos(t)*np.cos(a+t)**(L-1),
       'deph':(np.cos(a)*np.cos(t))**L}[mode]
    return (1-C)/2
def check():
    rng=np.random.default_rng(672620933)
    modes=['coh','cut','bridge','deph']
    from twin_gate.verify import projector_control
    ctrl=0.;cmp=0
    max0=direct=full=parity=0.;errs={m:0. for m in modes};fourth=0.;n=0
    for w in (2,3,4,5):
        for L in (1,2,3,5):
            x,y=rng.uniform(-1.2,1.2,(2,w))
            gamma=rng.uniform(.16,1.1)
            U,R,_=exchange(w,gamma)
            cc=list(combinations(range(w),2));ix=[(1<<i)+(1<<j) for i,j in cc]
            T=lambda v:np.array([v[i]*v[j] for i,j in cc])
            amp=T(x)-U[np.ix_(ix,ix)].conj().T@T(R@x)
            ref4=np.zeros(w)
            for (i,j),z in zip(cc,amp):ref4[[i,j]]+=float(abs(z)**2)/(16*L**2)
            def res(e):return probs(e*x,e*R@x,gamma,L,-1,'coh')/e**4
            ext=(4*res(.01)-res(.02))/3
            fourth=max(fourth,float(max(abs(ext-ref4))))
            for b in [y,R@y]:
                for mode in modes:
                    n+=1
                    pp=arms(x,b,gamma,L,mode)
                    for k,s in enumerate([1,-1]):
                        if w<=3:
                            q=np.array(projector_control(x,b,gamma,L,s,mode))@exchange(w,gamma)[2]
                            ctrl=max(ctrl,float(max(abs(pp[k]-q))));cmp+=1
                        direct=probs(x,b,0.,L,s,mode)
                        max0=max(max0,float(max(abs(direct-analytic0(x,b,L,s,mode)))))
                    parity=max(parity,float(np.max(abs(pp-arms(-x,b,gamma,L,mode)[::-1]))))
                    if mode=='deph':full=max(full,float(np.max(abs(pp[0]-pp[1]))))
                    if mode=='bridge' and L==1:assert np.allclose(pp[0],pp[1],atol=1e-13)
                    def score(e):
                        p=arms(e*x,e*b,gamma,L,mode)
                        return (p[0]-p[1])/e**2
                    ext=(4*score(.001)-score(.002))/3
                    signal=x*(R.T@b)
                    exact=dict(coh=signal,cut=signal/L,bridge=(L-1)/L**2*((R*R).T@((R@x)*b)),deph=signal*0)[mode]
                    errs[mode]=max(errs[mode],float(max(abs(ext-exact))))
    assert ctrl<1.e-12 and max0<1.e-12 and full<1.e-13 and parity<1.e-12 and fourth<1.e-7 and max(errs.values())<1.e-10
    return dict(cases=n,control_checks=cmp,control_error=ctrl,unmixed=max0,full_contrast=full,sign=parity,quadratic=errs,fourth=fourth)
def pmf(n,p):
    k=np.arange(n+1)
    return np.array([comb(n,int(i)) for i in k])*np.power(p[...,None],k)*np.power(1-p[...,None],n-k)
def coeff(p):return ((np.sqrt(p)+np.sqrt(1-p))/np.sqrt(2),(np.sqrt(p)-np.sqrt(1-p))/np.sqrt(2))
def study(n=16,m=16,tau=1.5,L=3):
    """Binary parity submodel. Each half has n entries and each arm m shots."""
    q=np.arange(n+1);v=coeff((q+.5)/(n+1))[1]
    angles=np.arctan(2*np.sqrt(n)*v/tau)
    c0,c=coeff((q[:,None]+q[None,:]+.5)/(2*n+1.))
    out={}
    for name in ['coh','unmixed','uncompensated','bridge','cut','deph','pilot']:
        gamma=0. if name=='unmixed' else pi/4
        _,R,_=exchange(2,gamma)
        P=np.zeros((2,n+1,n+1))
        for i,x in enumerate(angles):
            for j,y in enumerate(angles):
                b=np.array([y,0.])
                if name!='uncompensated':b=R@b
                P[:,i,j]=arms(np.array([x,0.]),b,gamma,L,name if name in ['bridge','cut','deph'] else 'coh')[:,0]
        p,h=P
        pm=pmf(m,p)[...,None]*pmf(m,h)[...,None,:]
        assert np.max(abs(pm.sum((2,3))-1))<1.e-12
        def gain(x,y):
            return np.ones_like(x+y) if name=='pilot' else np.clip(2*(x-.5*y),0.,1.)
        ideal=gain(p,h)
        t=np.arange(m+1)/m
        shot=gain(t[:,None],t[None,:])
        def norm(a,b):
            z=np.sqrt(a*a+b*b)
            return a/z,b/z
        r,d=norm(c0,c*ideal)
        r2,d2=norm(c0[...,None,None],c[...,None,None]*shot)
        # Each root is positive because the single contrast is smaller than the DC term.
        shot_r=(r2*pm).sum((2,3));shot_d=(d2*pm).sum((2,3))
        jitter=(1-r*shot_r-d*shot_d)
        upper=4*c*c*(p*(1-p)+.25*h*(1-h))/(2*c0*c0*m)
        if name=='pilot':upper=np.zeros_like(jitter)
        assert np.max(jitter-upper)<1.e-12
        out[name]={}
        for eta in (0.,.25,.5,.8):
            target=.5*(1+eta)
            z=pmf(n,np.asarray(target));weights=np.outer(z,z)
            a,b=coeff(target)
            avg=lambda v:float(np.sum(weights*v))
            out[name][str(eta)]=dict(ideal=avg(1-a*r-b*d),shots=avg(1-a*shot_r-b*shot_d),jitter=avg(jitter),bound=avg(upper))
    return out
def display(db):
    print(db['checks']);print('eta    method    ideal expected H²    16-shot expected H²    H² jitter    upper bound')
    for eta in db['risk']['coh']:
        for name,row in db['risk'].items():print(eta,name,*['%.9f'%x for x in row[eta].values()])
if __name__=='__main__':
    import contextlib
    file=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:db=json.loads(file.read_text())
    else:
        db=dict(checks=check(),risk=study())
        if '--save' in sys.argv:
            file.write_text(json.dumps(db,indent=1)+'\n')
            with file.with_suffix('.txt').open('w') as f,contextlib.redirect_stdout(f):display(db)
        else:
            ref=json.loads(file.read_text())
            for k,v in db['risk'].items():
                for e,row in v.items():
                    assert all(abs(z-ref['risk'][k][e][j])<1.e-10 for j,z in row.items())
    display(db)
