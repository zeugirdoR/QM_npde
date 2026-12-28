"""Deterministic compressed small-angle approximation. No D by D state."""
import numpy as np
from functools import lru_cache
import hm_graph,op,dynamic as dy,twopop as tp
@lru_cache(18)
def layout(m,h):
    D=1<<m;ix=np.array([k for k in range(D) if k.bit_count()<=h])
    bs=np.arange(m);ab=1<<bs;bb=1<<((bs+1)%m)
    shifts=(ab,ab^bb)
    targets=np.unique(np.r_[ix,*[(ix[:,None]^r).ravel() for r in shifts]])
    dest=np.zeros(D,dtype=int);dest[targets]=np.arange(len(targets))
    return ix,targets,dest
def approximate(X,cfg,cut=2):
    """Return predicted cell law, rigorous H bound and dropped joint mass."""
    a,b,n=cfg;m=X.m;D=1<<m
    ix,Z,tail=op.sparse_kernel(m,cut,op.P[1:])
    rho=min(1.,(X.w*X.w)@tail)
    if rho>=1.-1.e-13:return X.r**2,1.,rho
    idx,targets,dest=layout(m,cut);assert np.array_equal(idx,ix)
    u=hm_graph.phase(m)*X.a
    # R holds arbitrary B rows labelled by 0 and single A excitations.
    # C holds arbitrary A columns labelled by retained and reachable B labels.
    R=np.zeros((m+1,D));R[0]=u
    A=op.rotate(Z.T*X.w,.015);C=np.zeros((len(targets),D));C[dest[ix]]=A
    for stage,z in enumerate((n*a,n*b)):
        if z==0:continue
        for i in range(m):
            j=(i+stage)%m;s=1<<j;t=1<<i;flip=t^(s if stage else 0)
            # Input B bit 1 requires A bit 0 and gives + amplitude.
            # Input B bit 0 requires A bit 1 and gives - amplitude.
            sel=(ix&t)>0
            v=A.reshape(len(ix),-1,2,s);c=C.reshape(len(C),-1,2,s)
            c[dest[ix[sel]^flip],:,1,:]+=z*v[sel,:,0,:]
            c[dest[ix[~sel]^flip],:,0,:]-=z*v[~sel,:,1,:]
            ids=np.arange(D//2);ids=(ids//t)*(t*2)+(ids%t)+t
            R[1+j,ids^flip]+=z*u[ids]
    # Inverse A Haar applied only to the occupied columns and to the A basis of R.
    F=dy.Frame(X.r)
    T=np.zeros((m+1,D));T[np.arange(m+1),np.r_[0,1<<np.arange(m)]]=1.
    Y=F.apply(T,True);V=F.apply(C,True)+R[:,targets].T@Y
    R[:,targets]=0.
    y=(V*V).sum(0)+np.sum(Y*((R@R.T)@Y),axis=0)
    assert y.min()>-1.e-12
    y=np.maximum(y,0.);y/=y.sum()
    L=n*m*(abs(a)+abs(b))
    bound=min(1.,np.sqrt(rho/(1.+np.sqrt(1.-rho)))+L**2/np.sqrt(2.))
    return y,bound,rho
