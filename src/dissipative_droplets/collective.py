"""An interacting array with a full count law independent of its conservative unitary.
Checks use the serialized three-qubit gates to construct a local channel on every matrix unit.
"""
import numpy as np
from scipy.linalg import expm
from scipy.stats import binom
import gates,pump

def kraus(k,l):
    text=pump.export(np.array([[k,l]]))
    V=np.eye(8,dtype=complex)[:,:2]
    for op in text.splitlines()[7:]:
        if op.startswith('reset'):break
        V=gates._matrix(op)@V
    return V.reshape(4,2,2)

def channel(p,r):
    w=binom.pmf(np.arange(17),16,p)
    G=(1-r)*np.eye(4).reshape(2,2,2,2)
    for k in range(17):
        for l in range(17):
            K=kraus(k,l)
            G=G+r*w[k]*w[l]*np.einsum('axi,ayj->xyij',K,K.conj())
    u,d=pump.rates(p)
    assert np.max(abs(G[1,1]-np.diag([r*u,1-r*d])))<1.e-13
    assert np.max(abs(G[0,0]-np.diag([1-r*u,r*d])))<1.e-13
    return G

def evolve(rho,G,K):
    a=rho.reshape((2,)*(2*K))
    for j in range(K):
        a=np.moveaxis(np.tensordot(G,a,axes=((2,3),(j,j+K))),(0,1),(j,j+K))
    return a.reshape(rho.shape)

def transfer(K,p,r):
    u,d=pump.rates(p);v=np.arange(K+1)
    return np.stack([np.convolve(binom.pmf(v[:s+1],s,1-r*d),binom.pmf(v[:K-s+1],K-s,r*u)) for s in v],axis=1)
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1.,-1.])
def layer(K,it,zz):
    W=np.eye(2**K)
    for j in [*range(0,K-1,2),*range(1,K-1,2)]:
        G=.5*(.62+.21*np.sin(it*.33+j))*(np.kron(X,X)+np.kron(Y,Y))
        G+=zz*(.48+.19*np.cos(.5*it+j))*np.kron(Z,Z)
        U=expm(-1j*G)
        W=np.kron(np.eye(2**j),np.kron(U,np.eye(2**(K-2-j))))@W
    return W
def negative(rho,K):
    b=rho.reshape((2,)*(2*K)).swapaxes(0,K).reshape(rho.shape)
    return float(np.maximum(-np.linalg.eigvalsh(b),0).sum())
def run():
    p=.37
    for r in [1.,.16]:
        G=channel(p,r)
        for K in [2,4,6]:
            B=transfer(K,p,r);w=np.array([j.bit_count() for j in range(2**K)])
            mask=np.eye(K+1)[w].T
            one=np.zeros((2**K,2**K),complex);ix=int('01'*(K//2),2);one[ix,ix]=1.
            rng=np.random.default_rng(1212+K)
            v=rng.standard_normal(2**K)+1j*rng.standard_normal(2**K);v/=np.linalg.norm(v)
            error=0;ent=0;dist=0;pre=0
            for initial in (one,np.outer(v,v.conj())):
                a=b=initial
                law=mask@a.diagonal().real
                for it in range(1,17):
                    ua=layer(K,it,1.);ub=layer(K,it,0.)
                    a=ua@a@ua.conj().T;b=ub@b@ub.conj().T
                    if initial is one:pre=max(pre,negative(a,K))
                    a=evolve(a,G,K);b=evolve(b,G,K)
                    law=B@law
                    if initial is one:ent=max(ent,negative(a,K))
                    error=max(error,np.max(abs(mask@a.diagonal()-law)),np.max(abs(mask@b.diagonal()-law)))
                    dist=max(dist,np.linalg.norm(a-b))
            print('K',K,'drive fraction',r,'max count error %.3g'%error,'max state change with ZZ %.6f'%dist,'NPT before/after drive from product %.6f %.6f'%(pre,ent))
            assert error<2.e-12 and dist>1.e-3 and pre>.01
            if r<.5:assert ent>.01
if __name__=='__main__':run()
