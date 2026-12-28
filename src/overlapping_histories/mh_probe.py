"""Matrix-free Walsh probing and independent checks for the logical echo.
Only NumPy and mh_local.py are needed. Run this file to repeat the note's checks.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from functools import lru_cache
from itertools import product
import mh_local as ml

@lru_cache(maxsize=5)
def meta(m):
    ids=np.arange(1<<m)
    parity=np.array([i.bit_count() for i in range(1<<m)],np.int32)
    d=[]
    for offset in (0,1):
        c=np.zeros(len(ids),int)
        for j in range(offset,m-1,2):c^=((ids>>j)&3)==3
        d.append((1.-2.*c)[:,None])
    return ids,parity,d

def _rotate(x,j,angle):
    z=x.reshape(-1,2,(1<<j)*x.shape[-1])
    c,s=np.cos(angle),np.sin(angle)
    u=z[:,0].copy()
    z[:,0]=c*u-s*z[:,1]
    z[:,1]=s*u+c*z[:,1]

def echo_cols(X,bits,a,tau,L,collide=True):
    """Columns of input amplitudes. O(m L D) operations per column."""
    x=np.asarray(X);single=x.ndim==1
    if single:x=x[:,None]
    D=len(x);m=D.bit_length()-1
    if 1<<m!=D:raise ValueError('Power-of-two first dimension required')
    x=np.array(x,dtype=np.complex128 if np.iscomplexobj(X) else np.float64,order='C',copy=True)
    ids,weight,sign=meta(m);drives=a*ml.table(m,bits,L)
    for ell in range(L):
        for j in range(m):_rotate(x,j,drives[ell,j])
        if collide and ell+1<L:x*=sign[ell%2]
    x=np.ascontiguousarray(x*np.exp(-1j*tau*weight)[:,None])
    for ell in reversed(range(L)):
        if collide and ell+1<L:x*=sign[ell%2]
        for j in reversed(range(m)):_rotate(x,j,-drives[ell,j])
    return x[:,0] if single else x

def exact(p,bits,a,tau,L,block=32):
    """Stream only occupied input columns and accumulate the complete output."""
    p=np.asarray(p);active=np.flatnonzero(p);D=len(p)
    q=np.zeros(D)
    for h in range(0,len(active),block):
        s=active[h:h+block];z=np.zeros((D,len(s)));z[s,np.arange(len(s))]=1.
        q+=(np.abs(echo_cols(z,bits,a,tau,L))**2)@p[s]
    return q

def columns(p,bits,a,tau,L,S,seed=501,block=32):
    """Yield independent-sign-randomized orthogonal Walsh probes in small batches."""
    D=len(p);m=D.bit_length()-1
    ids,weight,_=meta(m)
    rng=np.random.default_rng(seed)
    r=np.sqrt(p)*rng.choice([-1.,1.],D)
    J=rng.permutation(D)[:S]
    for h in range(0,S,block):
        y=J[h:h+block]
        b=1.-2.*(weight[ids[:,None]&y]&1)
        yield np.abs(echo_cols(r[:,None]*b,bits,a,tau,L))**2

def probe(p,bits,a,tau,L,S,seed=501,block=32):
    """Nonnegative, normalized unbiased approximation of the measured probability law."""
    if not 1<=S<=len(p) or not 1<=block:raise ValueError('1 ≤ S ≤ D and block ≥ 1 required')
    return sum(y.sum(axis=1) for y in columns(p,bits,a,tau,L,S,seed,block))/S

def dense_ref(m,bits,a,tau,L,mode='coherent'):
    """Small, independent, explicit tensor products in little-endian order."""
    U=np.eye(1<<m)
    for ell in range(L):
        R=np.ones((1,1))
        for j in range(m):
            b=a*2.**(-(j%bits))*(1+.25*np.cos((ell+1)*(j+1)))*(-1)**(ell+j)
            c,s=np.cos(b),np.sin(b)
            R=np.kron([[c,-s],[s,c]],R)
        if mode=='dephased':R=R**2
        U=R@U
        if mode=='coherent' and ell<L-1:
            for k in range(1<<m):
                for j in range(ell%2,m-1,2):
                    if (k>>j)&3==3:U[k]*=-1.
    if mode=='dephased':return U.T@U
    d=np.exp(-1j*tau*np.array([j.bit_count() for j in range(1<<m)]))
    W=U.T@(d[:,None]*U)
    return np.abs(W)**2

def H(p,q):return float(np.linalg.norm(np.sqrt(np.maximum(0,p))-np.sqrt(np.maximum(0,q)))/np.sqrt(2))
def checks():
    rng=np.random.default_rng(404);err={}
    def check(k,x,y):err[k]=max(err.get(k,0.),float(np.max(abs(x-y))))
    for m in range(2,7):
        for bits in [1,2]:
            D=1<<m;I=np.eye(D);p=rng.dirichlet(np.ones(D));a=rng.uniform(-1,1);tau=rng.uniform(-3,3);L=m
            K=dense_ref(m,bits,a,tau,L)
            check('dense echo',K,np.abs(echo_cols(I,bits,a,tau,L))**2)
            check('streamed columns',K@p,exact(p,bits,a,tau,L,7))
            check('all probes',K@p,probe(p,bits,a,tau,L,D,block=7))
            check('dephased',ml.dephased(I,bits,a,L),dense_ref(m,bits,a,tau,L,'dephased'))
            check('no collision',ml.no_collision(I,bits,a,tau,L),dense_ref(m,bits,a,tau,L,'free'))
            check('even',K,dense_ref(m,bits,-a,tau,L))
            check('local symmetry',ml.local(I,bits,a,tau,L),ml.local(I,bits,a,tau,L).T)
            check('local normalization',ml.local(I,bits,a,tau,L).sum(1),1.)
            check('local vectorized',ml.local(p,bits,a,tau,L),ml.local(I,bits,a,tau,L)@p)
            for S in (1,D//2):
                z=probe(p,bits,a,tau,L,S);check('probe normalization',z.sum(),1.)
                assert z.min()>=0.
            # Explicit path product differentiation. Do not use the signed-drive formula for V'.
            R=np.eye(D);dR=np.zeros((D,D));drive=ml.table(m,bits,L)
            for l in range(L):
                for j in range(m):
                    B=np.array([[0.,-1.],[1.,0.]])
                    A=np.kron(np.eye(D>>(j+1)),np.kron(B,np.eye(1<<j)))
                    dR+=drive[l,j]*A@R
                if l+1<L:
                    phase=meta(m)[2][l&1];R*=phase;dR*=phase
            z=np.exp(-1j*tau*meta(m)[1])[:,None];dU=dR.T@(z*R)+R.T@(z*dR)
            check('first probability derivative',2*np.real((R.T@(z*R)).conj()*dU),0.)
            B=abs(dU)**2;np.fill_diagonal(B,0.)
            B-=np.diag(B.sum(0))
            local2=np.zeros_like(B)
            for i in range(D):
                for j in range(m):
                    h=(((i>>(j+1))&1)*2+((i>>(j-1))&1 if j else 0))
                    val=4*np.sin(.5*tau)**2*ml.phases(m,bits,L)[j,h]**2
                    local2[i^(1<<j),i]+=val;local2[i,i]-=val
            check('quadratic coefficient',B,local2)
    for k,v in err.items():print(k,v);assert v<2e-12
    vals=[]
    for a in [.04,.02,.01,.005]:
        K=dense_ref(6,2,a,1.1,6);T=ml.local(np.eye(64),2,a,1.1,6)
        vals.append(np.max(np.sum(abs(K-T),axis=0))*.5)
    print('maximum column TV for a=.04,.02,.01,.005',vals)
    print('successive ratios',np.array(vals[:-1])/np.array(vals[1:]))
    assert np.all(np.array(vals[:-1])/np.array(vals[1:])>14)
def demo():
    rng=np.random.default_rng(83017)
    m=9;D=1<<m;ids=np.arange(D)
    point=((ids[:,None]>>(3*np.arange(3)))&7)/8.
    f=np.exp(1.2*np.cos(2*np.pi*(point[:,1]-point[:,0]))+1.1*np.cos(2*np.pi*(point[:,2]-point[:,1])))
    f/=f.sum();p=rng.multinomial(4096,f)/4096
    for a,tau in [(.05,.5),(.2,.5),(.55,1.1)]:
        K=abs(echo_cols(np.eye(D),3,a,tau,m))**2
        q=K@p;T=ml.local(p,3,a,tau,m)
        estimates={s:[] for s in (8,32,128,512)}
        for seed in range(12):
            y=np.hstack(list(columns(p,3,a,tau,m,512,seed,64)))
            for s,v in estimates.items():v.append(H(q,y[:,:s].mean(1)))
        print('fixture',a,tau,'H(input,exact)',H(p,q),'H(local,exact)',H(T,q),'mean H(probe,exact)',{s:float(np.mean(v)) for s,v in estimates.items()})
        assert max(estimates[D])<1.e-11
def calibrated():
    rng=np.random.default_rng(83017)
    m=9;D=1<<m;ids=np.arange(D)
    point=((ids[:,None]>>(3*np.arange(3)))&7)/8.
    f=np.exp(1.2*np.cos(2*np.pi*(point[:,1]-point[:,0]))+1.1*np.cos(2*np.pi*(point[:,2]-point[:,1])))
    f/=f.sum()
    for n,a,tau,lam in [(4096,1.65,.125,.7682857955805957),(65536,1.65,.04,.11073309788480401)]:
        p=rng.multinomial(n,f)/n
        K=abs(echo_cols(np.eye(D),3,a,tau,m))**2
        blend=lambda x:(1-lam)*p+lam*x
        q=blend(K@p);T=blend(ml.local(p,3,a,tau,m))
        e={s:[] for s in (8,32,128,512)}
        for seed in range(12):
            y=np.hstack(list(columns(p,3,a,tau,m,512,seed,64)))
            for s,v in e.items():v.append(H(q,blend(y[:,:s].mean(1))))
        print('calibrated',n,'H(input,exact)',H(p,q),'H(local,exact)',H(T,q),'mean H(probe,exact)',{s:float(np.mean(v)) for s,v in e.items()})
        assert max(e[D])<1.e-11
if __name__=='__main__':checks();demo();calibrated()
