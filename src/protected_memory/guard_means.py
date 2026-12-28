"""Pauli expansion of the changing two observables for packets of five modes."""
from guard import *
from itertools import product
@lru_cache(None)
def operators(beta,gamma,L):
    # Logical first-bit operator. The parity labels do not enter the unitary.
    m=5;N=1<<m;i=np.arange(N);u=np.eye(N,dtype=complex)
    for t in range(L):
        for j in range(m):u=np.cos(beta/2)*u-1j*np.sin(beta/2)*u[i^(1<<j)]
        for a,b in matching(m,t):
            h=1-2*((i>>a^i>>b)&1)
            u*=np.exp(-.5j*gamma*h[:,None])
    obs=np.array([(u.conj().T@u[i^(1<<a)]).real for a in range(m)])
    bits=(i[:,None]>>np.arange(m))&1
    basis=np.array(list(product(range(3),repeat=m)))
    mats=[]
    for s in basis:
        f=int((1<<np.flatnonzero(s==1)).sum());z=1.-2*((bits[:,s==2].sum(1))%2)
        mats.append(obs[:,i,i^f]@z/N)
    coef=np.stack(mats,axis=1)
    return [(basis[abs(row)>1.e-13],row[abs(row)>1.e-13]) for row in coef]
def exact(x,r):
    p=np.sin(x).prod(2)
    u=np.ones_like(p);z=np.zeros_like(p)
    v=np.stack((u,np.cos(x).prod(2),np.sin(x[:,:,0])),axis=1)
    w=np.stack((p,z,np.sin(x[:,:,1])),axis=1)
    ans=np.empty((len(x),3,5));ans[:,0]=p
    for i,(basis,c) in enumerate(operators(r.beta,r.gamma,r.L)):
        e=np.broadcast_to(c,(len(x),len(c))).copy()
        for j in range(5):
            if i!=j:e*=v[:,basis[:,j],j]
        ans[:,1,i]=np.sum(e*v[:,basis[:,i],i],axis=1)
        ans[:,2,i]=np.sum(e*w[:,basis[:,i],i],axis=1)
    return ans
