"""Fully connected graph. No independence assumption after its first pulse."""
import numpy as np
from itertools import combinations
from network import law
def schedule(t,gamma=np.pi/2):
    L=len(t)
    return [(i,j,gamma/L) for i,j in combinations(range(1,L+1),2)]+[(0,j,a) for j,a in enumerate(t,1)]
def dephased(X,edges):
    # Marginals evolve by stochastic exchange even if other marginals are correlated.
    v=np.zeros(len(X));v[0]=1.
    for i,j,a in reversed(edges):
        u=(v[j]-v[i])*np.sin(a)**2;v[i]+=u;v[j]-=u
    return law(v@(X**2))
def literal(X,edges):
    v=X[0].astype(complex)
    for x in X[1:]:v=v[...,None]*x
    for i,j,a in edges:v=np.cos(a)*v-1j*np.sin(a)*v.swapaxes(i,j)
    return (abs(v.reshape(len(X[0]),-1))**2).sum(1)
def split(X):
    # Choose common direction. QR retains the complete input span, even at degeneracies.
    e=X.sum(0);e/=np.linalg.norm(e)
    V=np.linalg.qr(np.vstack((e,X)).T,mode='reduced')[0].T
    V[0]*=np.sign(V[0]@e)
    W=X@V.T;alpha=W[:,0]
    if np.min(abs(alpha))<1.e-9:raise ValueError('Choose a different anchor for this input')
    z=W[:,1:]/alpha[:,None];p=np.array([1.])
    for r in W[:,1:]:
        y=r@r;p=np.convolve(p,[1-y,y])
    return V,alpha,z,p
from functools import lru_cache
@lru_cache(None)
def triples(n):
    return list(combinations(range(n),3))
@lru_cache(None)
def mapping(n,i,j):
    keys=triples(n);index={t:k for k,t in enumerate(keys)}
    groups={}
    for k,t in enumerate(keys):
        if i not in t and j not in t:continue
        u=[j if x==i else i if x==j else x for x in t]
        v=tuple(sorted(u))
        perm=(0,)+tuple(1+v.index(x) for x in u)
        groups.setdefault(perm,[]).append((k,index[v]))
    return [(perm,*np.array(h).T) for perm,h in groups.items()]
def cutoff(X):
    from math import comb
    n,D=X.shape;r=min(n,D-1)
    return 3 if comb(n,3)*r**3<=100000 else 2
def simulate(X,edges,order=2):
    """Up to three excitations. Replace remaining mass with vacuum, never renormalize branches."""
    if order not in (1,2,3):raise ValueError('Use order 1, 2 or 3')
    V,alpha,z,p=split(X);n,r=z.shape
    a0=np.prod(alpha);Y=(a0*z).astype(complex)
    if order>=2:
        Z=(a0*np.einsum('ia,jb->ijab',z,z)).astype(complex)
        Z[np.arange(n),np.arange(n)]=0.
    if order==3:
        indices=np.array(triples(n))
        T=(a0*np.einsum('pa,pb,pc->pabc',*(z[idx] for idx in indices.T))).astype(complex)
    for i,j,a in edges:
        b=-1j*np.sin(a)*np.exp(1j*a)
        delta=b*(Y[j]-Y[i]);Y[i]+=delta;Y[j]-=delta
        if order>=2:
            # Z_ji is the transpose of Z_ij, with both diagonal blocks zero.
            pair=Z[i,j]+b*(Z[j,i]-Z[i,j])
            update=b*(Z[j]-Z[i])
            Z[i]+=update;Z[j]-=update
            Z[i,i]=0.;Z[j,j]=0.
            Z[i,j]=pair;Z[j,i]=pair.T
            Z[:,i]=Z[i].transpose(0,2,1);Z[:,j]=Z[j].transpose(0,2,1)
        if order==3:
            U=T.copy()
            for perm,dst,src in mapping(n,i,j):
                T[dst]+=b*(U[src].transpose(perm)-U[dst])
    f=np.r_[a0,Y[0]]
    C=np.outer(f,f.conj())
    if order>=2:
        # One excitation on a discarded site and zero or one on the hub.
        M=np.vstack([Y[1:].ravel(),Z[0,1:].transpose(1,0,2).reshape(r,-1)])
        C+=M@M.conj().T
        a=np.sum(abs(Z[1:,1:])**2)*.5
    else:a=np.sum(abs(Y[1:])**2)
    if order==3:
        # The lexicographic list starts with all triples (0,i,j).
        ii,jj=np.triu_indices(n-1,1);count=len(ii)
        M=np.vstack([Z[ii+1,jj+1].ravel(),T[:count].transpose(1,0,2,3).reshape(r,-1)])
        C+=M@M.conj().T
        a=np.sum(abs(T[count:])**2)
    tail=p[order+1:].sum()
    C[0,0]+=a+tail
    q=law(np.einsum('ix,ix->x',V,C.real@V))
    bound=np.sqrt(tail/(1+np.sqrt(a/(a+tail)))) if a+tail else 0.
    return q,float(bound),float(tail)
def brute_cut(X,edges,k=2):
    """Independent small-state test for projected law."""
    V,A,Z,p=split(X);m=len(V)
    w=X@V.T;v=w[0].astype(complex)
    for x in w[1:]:v=v[...,None]*x
    sectors=sum((axis!=0).astype(int) for axis in np.ogrid[tuple(slice(0,m) for _ in X)])
    v[sectors>k]=0.
    for i,j,a in edges:v=np.cos(a)*v-1j*np.sin(a)*v.swapaxes(i,j)
    return (abs(V.T@v.reshape(m,-1))**2).sum(1)+p[k+1:].sum()*V[0]**2
def verify():
    rng=np.random.default_rng(910402);err=0.;ratio=0.;count=0
    for D,n in [(2,7),(4,5),(8,4),(16,3)]:
        for i in range(8):
            X=rng.random((n,D));X/=np.linalg.norm(X,axis=1)[:,None]
            edges=[(j,l,rng.normal()) for j,l in combinations(range(n),2)]
            rng.shuffle(edges);edges+=edges[::-2];full=literal(X,edges)
            for k in (1,2,3):
                q,h,tail=simulate(X,edges,k);count+=1
                err=max(err,max(abs(q-brute_cut(X,edges,k))))
                if h>1.e-12:ratio=max(ratio,np.linalg.norm(np.sqrt(q)-np.sqrt(full))/np.sqrt(2)/h)
    assert err<1e-12 and ratio<=1+1e-12
    print(count,'arbitrary graph checks, max projection error',err,'largest actual H / bound',ratio)
if __name__=='__main__':verify()
