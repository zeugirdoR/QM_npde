"""Fixed-width transfer matrices for an arbitrarily large two-sweep memory ring."""
from functools import lru_cache
import numpy as np
import population as m
I=np.eye(2);X=I[::-1];Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1.])
@lru_cache(None)
def local(wrap,bit,a,t,reverse=False,dephase=False):
    # Edge state e=(u,v), u selects a Pauli pair in sweep 1, v in sweep 2.
    P,Q=(Z,X) if reverse else (X,Z)
    T=np.zeros((4 if dephase else 2,4,4),complex)
    R=m.rotation(a*bit);weights=(np.cos(t),-1j*np.sin(t))
    def act(N,incoming,outgoing):
        x=(I,N)[incoming];y=(I,Y)[outgoing]
        return x@y if wrap else y@x
    for e in range(4):
        for f in range(4):
            u,v=f&1,f>>1
            left=R.T@act(Q,e>>1,v)
            right=act(P,e&1,u)@R[:,0]
            vec=(left*right[None,:]).reshape(-1) if dephase else left@right
            T[:,e,f]=weights[u]*weights[v]*vec
    return T
def tensors(M,r,a,t,reverse=False,dephase=False):
    return [local(i==0,(int(r)>>i)&1,a,t,reverse,dephase) for i in range(M)]
def double(t,s):
    return np.einsum('yij,ykl->yikjl',t,s.conj()).reshape(len(t),16,16)
def overlap(M,r,s,a,t,reverse=False,dephase=False):
    U=tensors(M,r,a,t,reverse,dephase);V=tensors(M,s,a,t,reverse,dephase)
    A=np.eye(16)
    for u,v in zip(U,V):A=A@double(u,v).sum(0)
    return float(np.trace(A).real)
def amplitude(M,r,y,a,t,reverse=False,dephase=False):
    A=np.eye(4)
    for u,j in zip(tensors(M,r,a,t,reverse,dephase),y):A=A@u[j]
    return np.trace(A)
def draw_environment(M,r,a,t,rng,reverse=False,dephase=False):
    T=tensors(M,r,a,t,reverse,dephase)
    seq=[double(v,v) for v in T]
    right=[None]*M;B=np.eye(16)
    for i in reversed(range(M)):
        right[i]=B;B=seq[i].sum(0)@B
    v=np.eye(16);out=[]
    for R,U in zip(right,seq):
        weights=np.einsum('ij,yjk,ki->y',v,U,R).real
        weights=np.maximum(weights,0.)
        k=rng.choice(len(weights),p=weights/weights.sum())
        v=v@U[k];v/=np.max(np.abs(v));out.append(k)
    return out
def sample_one(c,labels,M,a,t,rng,reverse=False,dephase=False):
    k=rng.choice(len(c),p=abs(c)**2);y=draw_environment(M,labels[k],a,t,rng,reverse,dephase)
    lookup={r:amplitude(M,r,y,a,t,reverse,dephase) for r in set(labels)}
    vec=m.tr.walsh(c*np.array([lookup[r] for r in labels]))
    w=np.abs(vec)**2
    return int(rng.choice(len(w),p=w/w.sum()))
if __name__=='__main__':
    from settings import A,T
    rng=np.random.default_rng(452);maxerr=0.;cnt=0
    for M in range(2,7):
        for rev in [False,True]:
            for dep in [False,True]:
                G=m.gram(M,A,T,rev,dep);J=m.branches(M,A,T,rev,dep)
                for i in range(16):
                    r,s=map(int,rng.integers(1<<M,size=2))
                    y=draw_environment(M,r,A,T,rng,rev,dep)
                    j=sum((b>>int(dep))<<k for k,b in enumerate(y))
                    if dep:j=(j<<M)+sum((b&1)<<k for k,b in enumerate(y))
                    maxerr=max(maxerr,abs(overlap(M,r,s,A,T,rev,dep)-G[r,s]),
                               abs(amplitude(M,r,y,A,T,rev,dep)-J[r,j]))
                    cnt+=1
                c=np.ones(1<<M)/np.sqrt(1<<M)
                assert 0<=sample_one(c,np.arange(1<<M),M,A,T,rng,rev,dep)<len(c)
    print('comparisons',cnt,'max absolute error',maxerr)
    assert maxerr<1e-12
    for M in [12,24,48,96,192]:
        r=sum(int(x)<<i for i,x in enumerate(rng.integers(2,size=M)))
        for dep in (False,True):
            val=overlap(M,r,r,A,T,False,dep)
            y=draw_environment(M,r,A,T,rng,False,dep)
            alt=overlap(M,r,r^1,A,T,False,dep)
            print('M',M,'dephase',dep,'norm squared',val,'one flip overlap',alt,'environment bits',len(y)*(1+dep))
            assert abs(val-1)<1e-11 and abs(alt)<=1.+1e-11
