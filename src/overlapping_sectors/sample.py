"""Rejection-free classical samples of the raw joint measurement z = a + D*b.

For T=A.T@B and any set P of second addresses, the unnormalized event
(a,b in P) has mass A[:,a].T @ G[P] @ A[:,a], G[P]=B[:,P]@B[:,P].T.
A binary tree of these Gram matrices supplies conditional prefix probabilities.
The frequent b=0 case is split out as a separate first branch. No word is
discarded and no D-by-D state or probability matrix is built by the sampler.
"""
import numpy as np


def _mass(rows,grams):
    if grams.ndim==2:
        v=np.einsum('ij,ij->i',rows@grams,rows)
    else:
        v=np.einsum('ij,ijk,ik->i',rows,grams,rows)
    # A PSD quadratic form can be slightly negative at the roundoff floor.
    return np.maximum(v,0.)


def _setup(A,B):
    if np.iscomplexobj(A) or np.iscomplexobj(B):
        raise ValueError('Use real factors')
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    if A.ndim!=2 or A.shape!=B.shape or not min(A.shape):
        raise ValueError('A and B must have the same nonempty (rank, D) shape')
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('Expected finite factors')
    r,D=A.shape
    if D>3037000499:raise ValueError('Measurement word exceeds int64 capacity')
    n=1<<(D-1).bit_length()
    tree=np.zeros((2*n,r,r))
    # The top-level b=0 branch is separate from all nonzero prefix rectangles.
    np.einsum('ij,ik->ijk',B[:,1:].T,B[:,1:].T,out=tree[n+1:n+D])
    h=n
    while h>1:
        tree[h//2:h]=tree[h:2*h:2]+tree[h+1:2*h:2]
        h//=2
    rows=np.ascontiguousarray(A.T)
    head=(rows@B[:,0])**2
    tail=_mass(rows,tree[1])
    marginal=head+tail
    if not abs(marginal.sum()-1)<1.e-9:
        raise ValueError('Expected a unit-norm joint pure state')
    return rows,tree,head,marginal


def sample(A,B,L,rng):
    """Return L joint words from real normalized factors, for any D>=1.

    Preprocessing costs O(D*r^2), with r rows in A,B. A binary search in
    the cumulative marginal and a Gram-prefix descent for the second address
    cost O((1+r^2)*log D) per draw. Work arrays are batched.
    """
    if int(L)!=L or L<0:raise ValueError('Expected a nonnegative integer draw count')
    L=int(L)
    rows,tree,head,marginal=_setup(A,B)
    n=len(tree)//2;D,r=rows.shape
    cdf=np.cumsum(marginal);cdf/=cdf[-1]
    a=np.searchsorted(cdf,rng.random(L),side='right').astype(np.int64)
    # Draw the b=0 event exactly, then refine only the complementary branch.
    active=np.flatnonzero(rng.random(L)*marginal[a]>=head[a])
    block=max(1,524288//(r*r))
    for lo in range(0,len(active),block):
        pos=active[lo:lo+block];sub=rows[a[pos]]
        nodes=np.ones(len(pos),dtype=np.int64)
        for _ in range(n.bit_length()-1):
            nodes*=2
            left=_mass(sub,tree[nodes]);right=_mass(sub,tree[nodes+1])
            total=left+right
            if np.any(total<=0):
                raise ArithmeticError('Degenerate conditional mass at working precision')
            nodes+=(rng.random(len(nodes))*total>=left)
        b=nodes-n
        assert np.all((b>=1)&(b<D))
        a[pos]+=D*b
    return a


def _verify(A,B):
    # Test the full implied probability table and every prefix against a
    # separate dense calculation. Only used for the small reference cases.
    T=A.T@B
    P=T*T
    D=len(P);rows,tree,head,ma=_setup(A,B);n=len(tree)//2
    target=P.copy();target[:,0]=0
    refl=np.zeros((D,2*n));refl[:,n:n+D]=target
    for k in reversed(range(1,n)):refl[:,k]=refl[:,2*k]+refl[:,2*k+1]
    err=[max(abs(head-P[:,0])),max(abs(ma-P.sum(axis=1)))]
    implied=np.zeros_like(refl)
    implied[:,1]=_mass(rows,tree[1])
    for j in range(1,2*n):
        err.append(np.max(abs(_mass(rows,tree[j])-refl[:,j])))
        if j<n:
            l=_mass(rows,tree[2*j]);r=_mass(rows,tree[2*j+1]);z=l+r
            for idx,num in enumerate((l,r)):
                implied[:,2*j+idx]=implied[:,j]*np.divide(num,z,out=np.zeros(D),where=z>0)
    q=implied[:,n:n+D].copy();q[:,0]=head
    return max(err),np.max(abs(q-P))


def test():
    import time,truth,sectors as st
    from roots import Grid
    rng=np.random.default_rng(407657)
    errs=[]
    for D in [1,2,4,7,8,13,16,32,64]:
        for r in (1,3,6):
            for mode in range(4):
                A=rng.normal(size=(r,D));B=rng.normal(size=(r,D))
                if mode==1:B[:,1:]=0.
                if mode==2 and D>1:B[:,0]=0.
                if mode==3 and D>1:A[:,0]=0.;B[:,1::3]=0.
                A/=np.linalg.norm(A.T@B)
                errs.append(_verify(A,B))
                z=sample(A,B,8192,rng)
                assert len(z)==8192 and z.min()>=0 and z.max()<D*D
                assert np.all((A.T@B).T.ravel()[z]!=0)
                if D==8 and r==3 and mode==0:
                    N=300000;z=sample(A,B,N,rng)
                    emp=np.bincount(z,minlength=D*D)/N
                    tv=.5*np.sum(abs(emp-(A.T@B).T.ravel()**2))
                    assert tv<.015
                    print('Raw-pair TV on',N,'draws, D',D,'r',r,tv)
    print('Small dense tests',len(errs),'max prefix and implied joint errors',np.max(errs,axis=0))
    assert np.max(errs)<1.e-11
    g=Grid(4,3);D=g.M
    X=truth.data('mixture',g,4096,1952841126)
    s,b,_,_=st.pilots(g,X)
    A,B=st.learn(g,s,b).build(s).factors(.25)
    rows,tree,head,ma=_setup(A,B)
    L=65536;elapsed=[]
    for j in range(5):
        start=time.perf_counter();z=sample(A,B,L,rng)
        elapsed.append((time.perf_counter()-start)*1.e3)
        assert z.dtype==np.int64 and len(z)==L and min(z)>=0 and max(z)<D*D
    tail=1-head.sum()
    print('Mixture D',D,'N',len(X),'seed',1952841126,'rank bound',len(A),'tree bytes',tree.nbytes)
    print('Expected nonzero b probability',tail,'observed in last draw batch',np.mean(z>=D))
    print('Median ms to prepare Gram tree and return',L,'raw words from existing factors',np.median(elapsed))
    print('All words retained. No rejection or postselection.')


if __name__=='__main__':test()
