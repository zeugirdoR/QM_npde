"""Independent current, charge law, null and finite-shot checks. Only NumPy is needed."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from itertools import product
import sys,json
import numpy as np

I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
ZI,IZ=np.kron(Z,I),np.kron(I,Z)
T=ZI+IZ
J=np.kron(Y,X)-np.kron(X,Y)

def gate(g,d):
    h=(g*(np.kron(X,X)+np.kron(Y,Y))+d*np.kron(Z,Z))/2
    a,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*a))@v.conj().T

def init_state(theta,lam):
    # Trace A after the rotations and CX. The array is indexed by [A,B].
    r=np.ones((1,1),complex)
    for u,v in theta:
        a,b=np.pi/4-u/2,np.pi/4-v/2
        f=lam*np.sin(u)**2
        psi=np.array([[np.cos(a)*np.cos(b),np.cos(a)*np.sin(b)],
                      [np.sin(a)*np.sin(b),np.sin(a)*np.cos(b)]])
        psi=psi*np.exp(1j*f*np.array([-.5,.5]))
        r=np.kron(r,psi.T@psi.conj())
    return r

def matchings(m,layout):
    for t in range((m-1).bit_length()):
        q=1<<t
        stride={'tree':2*q,'cascade':q//2 if t%2 else 2*q,'butterfly':1}[layout]
        yield [(i,i+q) for i in range(0,m-q,stride) if not i&q]

def act(r,u,i,j,m):
    # Tensor indices 0 through m-1 are row qubits, final index is the column.
    y=r.reshape((2,)*m+(-1,))
    a=np.moveaxis(y,[i,j],[0,1])
    return np.moveaxis((u@a.reshape(4,-1)).reshape(a.shape),[0,1],[i,j]).reshape(r.shape)

def direct(theta,g,d,lam,layout,control):
    m=len(theta);r=init_state(theta,lam)
    U=gate(g,d)
    vals=np.arange(1<<m)
    spins=1-2*((vals[:,None]>>np.arange(m-1,-1,-1))&1)
    def law():
        p=r.diagonal().real
        return p@spins,np.bincount((spins<0).sum(1),weights=p,minlength=m+1)
    z,k=law()
    prev=z.copy()
    x=np.cos(theta[:,1]);f=np.sin(theta[:,0])**2
    w=x*np.exp(1j*lam*f)
    init=z.copy()
    k0=k.copy()
    hist=[]
    for t,edges in enumerate(matchings(m,layout)):
        if control=='full' or (control=='gap' and t>0):
            r=np.diag(r.diagonal());w[:]=0
        c,s=np.cos(g),np.sin(g)
        for i,j in edges:
            # Compare a closed one-site recursion with an independent dense propagation.
            zi,zj=z[i],z[j]
            wi,wj=w[i],w[j]
            flow=s*s*(zj-zi)+s*c*(wi*wj.conjugate()).imag
            z[i],z[j]=zi+flow,zj-flow
            def wt(u,v,a,b):
                return c*u*(np.cos(d)+1j*b*np.sin(d))+s*v*(np.sin(d)-1j*a*np.cos(d))
            w[i],w[j]=wt(wi,wj,zi,zj),wt(wj,wi,zj,zi)
            r=act(act(r,U,i,j,m).conj().T,U,i,j,m).conj().T
        exact,k=law()
        C=float(np.sum((z-prev)*f))
        if t==0:
            extra=float(sum((f[i]-f[j])*s*c*x[i]*x[j]*np.sin(lam*(f[i]-f[j])) for i,j in edges))
            if control=='full':extra=0.
            diff=float(sum((f[i]-f[j])*s*s*(prev[j]-prev[i]) for i,j in edges))
            assert abs(C-extra-diff)<1.e-11
            assert extra>=-1.e-12
        hist.append(dict(means=float(abs(exact-z).max()),sector=float(abs(k-k0).max()),
                  zsum=abs(float((exact-init).sum())),var=abs(float(k@((m-2*np.arange(m+1)-init.sum())**2)-sum(1-init**2)))))
        prev=z.copy()
    p=r.diagonal().real
    assert np.min(p)>=-1.e-12 and abs(p.sum()-1)<1.e-12
    return z,spins,p,hist

def hellinger_test(cap=False):
    # Enumerate both terminal words for one shot per orientation, m=3.
    theta=np.array([[.52,.78],[-1.14,.65],[-.25,-.28]])
    spec=[direct(t,.42,.74,1.5,'cascade','coh') for t in (theta,theta[:,::-1])]
    W=np.kron(np.array([[1,1],[1,-1]]),np.array([[1,1],[1,-1]]))/2
    c=W@np.sqrt([.51,.23,.15,.11])
    base,kappa,gamma=.62,.5,1.
    def root(z):
        if cap:
            lo,hi=-2.,2.
            for _ in range(60):
                t=(lo+hi)/2
                if np.clip(t+kappa*z,0,1).mean()>base:hi=t
                else:lo=t
            gains=np.r_[1.,np.clip(t+kappa*z,0,1)]
            assert abs(gains[1:].mean()-base)<1.e-12
        else:gains=np.r_[1.,np.clip(base+kappa*(z-gamma*z.mean()),0,1)]
        v=abs(W.T@(gains*c))
        return v/np.linalg.norm(v)
    truth=root((spec[0][0]+spec[1][0])/2)
    total=0.
    for i,j in product(range(8),repeat=2):
        z=(spec[0][1][i]+spec[1][1][j])/2
        total+=spec[0][2][i]*spec[1][2][j]*(1-root(z)@truth)
    init=np.sin(theta).prod(1)
    bound=kappa**2*(1-c[0]**2)/(4*c[0]**2)*(1+abs(gamma)*np.sqrt(sum(1-init**2))/3)**2
    if cap:
        trace=np.mean([np.sum(1-a[0]**2) for a in spec])-np.mean(1-init**2)
        bound=kappa**2*max(c[1:]**2)*trace/(4*c[0]**2)
    assert 0<=total<bound<1.
    return dict(expected_H2=float(total),bound=float(bound))

def validate():
    rng=np.random.default_rng(8123911)
    ans=dict(pair=0.,commutator=0.,sector=0.,var=0.,zsum=0.,means=0.,null_angles=0.)
    n=0;first=0
    for m in [2,3,4,5,6,7,8]:
        for layout in ['tree','cascade','butterfly']:
            theta=rng.uniform(-1.49,1.49,(m,2));g,d,lam=rng.uniform(.05,1.51),rng.uniform(-2.1,2.1),rng.uniform(.01,3.12)
            U=gate(g,d)
            ans['pair']=max(ans['pair'],float(abs(U.conj().T@ZI@U-np.cos(g)**2*ZI-np.sin(g)**2*IZ-.5*np.sin(2*g)*J).max()))
            ans['commutator']=max(ans['commutator'],float(abs(T@U-U@T).max()))
            for control in ('coh','full','gap'):
                for arm in (theta,theta[:,::-1]):
                    z,spins,p,hist=direct(arm,g,d,lam,layout,control)
                    for row in hist:
                        for k,v in row.items():ans[k]=max(ans[k],v)
                    n+=1
                    if control!='full':first+=1
            z,_,_,_=direct(theta*0,g,d,lam,layout,'coh')
            ans['null_angles']=max(ans['null_angles'],float(abs(z).max()))
    assert max(ans.values())<1.e-10
    return dict(cases=n,alignment_checks=first,max_errors=ans)

def uniform_law(n,tau,g,lam):
    # Stable normalized binomial masses for one half, using ratios about the mode.
    h=n//2
    assert n==2*h and h%2==0
    k=np.arange(h//2+1,h+1)
    b=np.cumprod((h-k+1)/k)
    p=np.r_[b[::-1],1.,b];p/=p.sum()
    v=(2*np.arange(h+1)-h)/(np.sqrt(h)*tau)
    f=v*v/(1+v*v);X=1/np.sqrt(1+v*v)
    def char(s):return p@np.exp(1j*s*f)
    C=np.sin(2*g)/2
    alignment=2*C*(p@X)**2*((p*f@np.exp(1j*lam*f))*char(lam).conjugate()).imag
    rms=abs(C)*(p@X**2)*np.sqrt(max(0.,1-abs(char(2*lam))**2))/2
    return dict(n=n,tau=tau,g=g,lam=lam,alignment=float(alignment),rms=float(rms))

def null_check():
    # Exhaust the four independent folded angle inputs for two modes, eight total rows.
    n=8;h=4;tau=1.;g=.25;lam=1.5
    p=np.array([1,4,6,4,1])/16
    rms2=align=0.
    for q in product(range(5),repeat=4):
        t=np.arctan((2*np.array(q)-h)/(np.sqrt(h)*tau)).reshape(2,2)
        prob=np.prod(p[list(q)])
        def current(th):
            f=np.sin(th[:,0])**2
            j= .5*np.sin(2*g)*np.prod(np.cos(th[:,1]))*np.sin(lam*(f[0]-f[1]))
            return j,(f[0]-f[1])*j
        a,u=current(t);b,v=current(t[:,::-1])
        rms2+=prob*((a+b)*.5)**2;align+=.5*prob*(u+v)
    z=uniform_law(n,tau,g,lam)
    err=max(abs(np.sqrt(rms2)-z['rms']),abs(align-z['alignment']))
    assert err<1.e-12
    return float(err)
def study():
    return dict(checks=validate(),null_check=null_check(),shot=hellinger_test(),cap_shot=hellinger_test(True),
        fitted_null=[uniform_law(n,tau,.12,lam) for n,tau,lam in [(256,1.,.75),(4096,2.5,2.25),(65536,2.5,.75)]],
        null=[uniform_law(n,tau,.25,1.5) for tau in (.5,1.,2.5) for n in (256,4096,65536)])
if __name__=='__main__':
    path=Path(__file__).with_suffix('.json')
    if '--read' in sys.argv:db=json.loads(path.read_text())
    else:
        db=study()
        if '--save' in sys.argv:path.write_text(json.dumps(db,indent=2)+'\n')
        elif path.exists():
            old=json.loads(path.read_text())
            for a,b in zip(db['null'],old['null'],strict=True):
                assert max(abs(a[k]-b[k]) for k in a)<1.e-10
            assert abs(db['shot']['expected_H2']-old['shot']['expected_H2'])<1.e-10
    for k,v in db.items():print(k,v)
