"""Full pilot-pair operator and finite-grid motional check. Units hbar=T=h=1.
No optimal matrix is supplied to the operator construction. True B is used
afterwards to test the action on the complete prepared-pair subspace.
"""
import numpy as np
from scipy.linalg import expm
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply

def exchange(n,d):
    """Identity on the address. Order (virtual axis, address, pilot port).
    Swap the virtual axis with ports 1..d, multiply by 2 there, give -1
    on slack port 0 and zero on outside port d+1.
    """
    D=d*n*(d+2)
    V=np.zeros((D,D))
    def ix(j,a,k): return (j*n+a)*(d+2)+k
    for j in range(d):
        for a in range(n):
            V[ix(j,a,0),ix(j,a,0)]=-1
            for k in range(d):
                V[ix(k,a,1+j),ix(j,a,1+k)]=2
    return V

def spectral(A,f):
    vals,U=np.linalg.eigh((A+A.T)/2)
    return (U*f(vals))@U.T

def compensated_log(phi,d,gap=.05):
    """Produce the full operator-valued log metric in order (axis, pair).
    phi is a real normalized address/port purification. The Kronecker
    blocks are constructed explicitly, so this is for small checks only.
    """
    n,k=phi.shape
    assert k==d+2 and np.isclose(np.linalg.norm(phi),1)
    a=n*k
    P=np.kron(phi.ravel(),phi.ravel())
    pair=a*a
    V=exchange(n,d)
    # Reorder W1 x W2 into (axis 1, axis 2, pilot 1, pilot 2).
    W=np.kron(V,V).reshape(d,a,d,a,d,a,d,a).transpose(0,2,1,3,4,6,5,7)
    W=W.reshape(d*d*pair,d*d*pair)
    R=np.kron(np.eye(d*d),2*np.outer(P,P)-np.eye(pair))
    D=(W+R@W@R)/2
    # Trace over the second virtual axis is just a sum of operator blocks.
    def av2(X):
        return np.trace(X.reshape(d,d,pair,d,d,pair),axis1=1,axis2=4).reshape(d*pair,d*pair)/d
    eig,U=np.linalg.eigh(D)
    logabs=av2((U*np.log(np.maximum(abs(eig),gap**2)))@U.T)
    signs=av2((U*np.clip(eig/gap**2,-1,1))@U.T)
    raw=logabs+spectral(np.eye(d*pair)+signs,lambda x: np.log(np.maximum(x,1/d)))
    av1=np.trace(raw.reshape(d,pair,d,pair),axis1=0,axis2=2)/d
    K=raw-np.kron(np.eye(d),av1)
    return D,K,P

def known(B):
    """Independent target from the determinant-constrained optimization."""
    val,U=np.linalg.eigh(B)
    pos=val>0
    g=abs(val)
    if pos.any() and (~pos).any():
        g=g/np.where(pos,(~pos).sum(),pos.sum())
    g/=np.exp(np.log(g).mean())
    return (U*g)@U.T

def make_pilot(d,s,weights,R):
    # Each row is a known address-controlled port rotation. Unequal weights
    # can also be realized by duplicating rows in a uniformly weighted file.
    w=np.array(weights)
    assert np.isclose(sum(w),1-s)
    phi=np.zeros((len(w),d+2))
    phi[:,0]=np.sqrt(s*w/(1-s))
    phi[:,1:d+1]=np.sqrt(w)[:,None]*R[:len(w)]
    return phi

def check_one(name,phi,d):
    D,K,P=compensated_log(phi,d)
    Q=np.kron(np.eye(d),P[:,None])
    Q2=np.kron(np.eye(d*d),P[:,None])
    L=Q.T@K@Q
    # No eigenstate selection. Q is the isometry embedding every axis input.
    rho=phi.T@phi
    B=2*rho[1:-1,1:-1]-rho[0,0]*np.eye(d)
    G=expm(L)
    errs=(np.linalg.norm(D@Q2-Q2@np.kron(B,B)),
          np.linalg.norm(K@Q-Q@L), np.linalg.norm(G-known(B)),
          abs(np.linalg.det(G)-1))
    assert max(errs)<2e-11
    lam=np.linalg.eigvalsh(B)
    if lam[0]<0<lam[-1]:
        assert abs(np.trace(np.linalg.solve(G,B)))<1.e-10
    print('%-13s B eigenvalues'%name,np.round(lam,6),'G eigenvalues',np.round(np.linalg.eigvalsh(G),6))
    print('   signal %.3g  leakage amplitude %.3g  shape %.3g  det %.3g'%errs)
    return L,G,K,P

def grid_motion(L,G,n,full=None):
    """Evolve an actual compact root [1-r^2]_+ with a skew finite difference.
    A full pilot x wave grid test uses all the matrix entries of K.
    Finer grids use the separately verified invariant subspace.
    """
    t=np.linspace(-2.,2.,n)
    dx=t[1]-t[0]
    x,y=np.meshgrid(t,t,indexing='ij')
    v=np.stack([x.ravel(),y.ravel()],axis=1)
    I=sp.eye(n,format='csr')
    D=sp.diags([-np.ones(n-1),np.ones(n-1)],[-1,1],shape=(n,n),format='csr')/(2*dx)
    X=[sp.diags(v[:,j],0,format='csr') for j in range(2)]
    deriv=[sp.kron(D,I,format='csr'),sp.kron(I,D,format='csr')]
    pieces={(i,j):(X[i]@deriv[j]+deriv[j]@X[i])*.25 for i in range(2) for j in range(2)}
    A=sum(L[i,j]*w for (i,j),w in pieces.items())
    assert sp.linalg.norm(A+A.T)<1e-12
    psi=np.maximum(0,1-(v*v).sum(1))
    psi/=np.linalg.norm(psi)
    u=expm_multiply(A,psi)
    if full is not None:
        K,P=full
        m=len(P)
        blocks=K.reshape(2,m,2,m)
        joint=sum(sp.kron(sp.csr_matrix((blocks[i,:,j,:]+blocks[j,:,i,:])/2),w,format='csr')
                  for (i,j),w in pieces.items())
        out=expm_multiply(joint,np.kron(P,psi))
        print('Joint evolution dimension',len(out),'factorization discrepancy %.3g'%np.linalg.norm(out-np.kron(P,u)))
        assert np.linalg.norm(out-np.kron(P,u))<1.e-10
    ref=np.maximum(0,1-np.einsum('ij,ij->i',v@G,v))
    ref/=np.linalg.norm(ref)
    norm=u@u
    fidelity=(ref@u)**2
    recovered=np.linalg.inv(8*((v.T*(u*u))@v))
    error=np.linalg.norm(recovered-G)/np.linalg.norm(G)
    print('grid %3d, total probability %.12f, overlap squared %.9f, relative metric error %.6g'%(n,norm,fidelity,error))
    assert abs(norm-1)<1.e-10
    return fidelity,error

def main():
    a=.41
    R=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    R3=np.linalg.qr(np.random.default_rng(205).normal(size=(3,3)))[0]
    L,G,K,P=check_one('2D peak',make_pilot(2,.75,[.25],R),2)
    check_one('2D mixed',make_pilot(2,.4,[.55,.05],R),2)
    check_one('3D mixed',make_pilot(3,.22,[.48,.30],R3),3)
    check_one('3D trace zero',make_pilot(3,.4,[.27,.33],R3),3)
    print('Rotated peak metric\n',G)
    grid_motion(L,G,25,(K,P))
    vals=[grid_motion(L,G,n) for n in (65,129,257)]
    assert vals[-1][0]>.9999 and vals[-1][1]<.002 and vals[-1][1]<vals[0][1]

if __name__=='__main__': main()
