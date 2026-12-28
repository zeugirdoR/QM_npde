"""Check Gram factorization, a convex fidelity upper bound and correlation limits."""
from math import sqrt
import numpy as np
from roots import Grid
import learner as ln
from check import H,mom
def dual(g,n,T,rank=4,iters=8,uniform_witness=False):
    q,r=ln.fit(g,n,pilot=T,rank=rank,iters=iters,detail=True)
    a=abs(r['c']);Z=r['Z'];w=a*a
    if uniform_witness:
        Z=np.diag(a)
        q=np.full(g.M,1/g.M)
    F=ln.transform(g,np.eye(g.M))
    X=Z@Z.conj().T
    assert np.max(abs(np.diag(X)-w))<1.e-12
    assert np.max(abs(np.diag(F.conj().T@X@F)-q))<1.e-12
    j=a>0;Dj=Z[j];m=w[j]
    lam=np.sqrt(np.maximum(1.e-18,T)/np.maximum(1.e-18,q))
    L=(F[j]*lam[None,:])@F[j].conj().T
    b=((L@Dj)*Dj.conj()).real.sum(1)/m
    z=np.linalg.eigvalsh(L-np.diag(b))[-1]
    y=b+z+1.e-10
    assert np.linalg.eigvalsh(np.diag(y)-L)[0]>-1.e-9
    upper=min(1.,.5*(m@y+np.sum(T/lam)))
    affinity=np.sqrt(T)@np.sqrt(q)
    assert affinity<upper+1.e-10
    # Maximal harmonic envelope for each cyclic displacement.
    A=(np.fft.ifftn(abs(np.fft.fftn(a.reshape((g.B,)*g.d)))**2)).real.ravel()
    assert max(abs(mom(g,q))-A)<1.e-10
    y=abs(ln.transform(g,a,True))**2
    assert max(abs(mom(g,y)-A))<1.e-10
    return H(q,T),sqrt(max(0.,1-upper))
def run():
    rng=np.random.default_rng(81029)
    for d,b in [(2,1),(2,2),(3,2)]:
        g=Grid(d,b)
        for j in range(16):
            n=rng.integers(1,18,size=g.M)
            T=rng.dirichlet(np.full(g.M,.5))
            dual(g,n,T)
    g=Grid(3,2)
    x=(np.arange(g.M)[:,None]>>(2*np.arange(3)))%4
    n=np.where(x[:,0]%2,3,2)
    T=(1.+.8*np.cos(.5*np.pi*x.sum(1)))/g.M
    T=T/T.sum()
    f,l=dual(g,n,T,iters=128)
    a=abs(ln.transform(g,np.sqrt(n/n.sum())))
    print('48 Gram, Fourier-envelope and dual checks passed')
    print('Impossible target test. Spectrum support',np.flatnonzero(a>1.e-12),'fitted H',f,'dual H lower bound',l,'analytic',H(T,np.ones(g.M)/g.M))
    uf,lb=dual(g,n,T,uniform_witness=True)
    print('Independent feasible uniform Gram witness. H',uf,'dual H lower bound',lb)
    assert abs(uf-H(T,np.ones(g.M)/g.M))<1.e-6 and lb>.2297 and f>uf
if __name__=='__main__':run()
