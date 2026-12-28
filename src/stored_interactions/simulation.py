"""Polynomial approximation of the measured laws for the dense pair-phase family.
The empirical product is built on each fresh draw, using no full D-by-D array."""
import numpy as np,math
from pathlib import Path
import dynamics as dy,adaptive as a
from roots import fwht
def pool_law(weightA,weightB,K,L,rev=False,phase=None):
    # The two pools are independent. K is restricted to their labels.
    F=np.ones_like(K,dtype=complex)
    for _ in range(L):
        if not rev:F*=K
        F-=2*(weightA@F)[None,:]
        F-=2*(F@weightB)[:,None]
        if rev:F*=K
    q=weightA*(abs(F)**2@weightB)
    if phase is None:return q
    phases,ref=phase
    rr=phases*np.sqrt(weightA)*(F@weightB)
    t=2*(rr*ref.conj()).real;u=q+abs(ref)**2
    return np.vstack([u+t,u-t])/4
def prefix_excluding(A,m,forbidden,rng):
    # Small demonstration using an explicit exclusion list and exact integer energies.
    # Each listed coordinate is excluded by subtracting its full Fourier energy.
    forb={k:abs2(v) for k,v in forbidden.items()};addr=0
    for j in range(m):
        x,y=a.fold(A,0),a.fold(A,1)
        w0=sum(abs2(v) for v in x.values())*(1<<(m-j-1))-sum(v for k,v in forb.items() if (k>>j)&1==0)
        w1=sum(abs2(v) for v in y.values())*(1<<(m-j-1))-sum(v for k,v in forb.items() if (k>>j)&1==1)
        assert w0>=0 and w1>=0 and w0+w1>0
        t=int(rng.random()*(w0+w1)>=w0)
        A=y if t else x
        addr|=t<<j;forb={k:v for k,v in forb.items() if (k>>j)&1==t}
    assert addr not in forbidden
    return addr,A[0]
def abs2(x):return int(x.real)**2+int(x.imag)**2
def kernel(A,B,m,kind):
    if kind=='equal':return np.where(np.equal.outer(A,B),-1.+0j,1.+0j)
    return np.exp(1j*np.pi*(np.array([[(int(x)^int(y)).bit_count() for y in B] for x in A])/m-.5))
def one_shot(A,m,kind,L,n,rng,idx=(),theta=0.,rev=False):
    Z=(1<<m)*sum(abs2(z) for z in A.values())
    def coeff(i):return sum(v*(-1 if (i&k).bit_count()&1 else 1) for k,v in A.items())
    fixed={int(i):coeff(int(i)) for i in idx}
    rem=Z-sum(abs2(v) for v in fixed.values())
    X=list(fixed);wa=[abs2(v)/Z for v in fixed.values()]
    if rem:
        X.extend(prefix_excluding(A,m,fixed,rng)[0] for _ in range(n))
        wa.extend([rem/Z/n]*n)
    Y=[prefix_excluding(A,m,{},rng)[0] for _ in range(n)]
    wa=np.array(wa);wb=np.full(n,1./n);K=kernel(X,Y,m,kind)
    phase=None
    if len(idx):
        ref=np.zeros(len(X),complex);ref[:len(idx)]=np.exp(1j*theta)/np.sqrt(len(idx))
        ph=np.ones(len(X),complex)
        for j,x in enumerate(fixed.values()):
            if x:ph[j]=x/abs(x)
        phase=ph,ref
    out=pool_law(wa,wb,K,L,rev,phase).clip(min=0.)
    assert abs(out.sum()-1)<1.e-9
    j=int(rng.choice(out.size,p=out.ravel()/out.sum()))
    return X[j%len(X)],j//len(X)
def test():
    rng=np.random.default_rng(194501)
    m=4;D=1<<m
    v=rng.normal(size=D)+1j*rng.normal(size=D);v/=np.linalg.norm(v)
    p=abs(v)**2;A=np.arange(D);K=kernel(A,A,m,'far');L=2
    q,g,F=dy.explicit(p,'far',L);idx=np.array([1,5,9])
    ref=np.zeros(D,complex);ref[idx]=1j/np.sqrt(len(idx))
    exact=dy.phase_law(q,v*g,1,idx,np.pi/2)
    tail=p.copy();tail[idx]=0;M=tail.sum()
    for n in (8,32,128,512):
        # Coalesce repeated labels. Independent test of the weighted norm comparison.
        est=np.zeros_like(exact);qest=np.zeros_like(q)
        for _ in range(2000):
            u=rng.multinomial(n,p)/n;w=rng.multinomial(n,p)/n
            qest+=pool_law(u,w,K,L)
            u2=M*rng.multinomial(n,tail/M)/n;u2[idx]=p[idx]
            est+=pool_law(u2,w,K,L,phase=(v/abs(v),ref))
        print('pool size',n,'TV estimated from 2000 averaged probability laws, discovery / phase',
              abs(q-qest/2000).sum()/2,abs(exact-est/2000).sum()/2)
    for m in [8,47,79]:
        X=rng.integers(4,size=(150,m+1))
        A=a.stream(X,m+1)
        t=one_shot(A,m,'far',3,64,rng)
        h=one_shot(A,m,'far',3,64,rng,[t[0]],np.pi/2)
        print('illustrative sparse draws, d',m+1,t,h)
    print('The tests on large dictionaries are individual draws only.')
if __name__=='__main__':test()
