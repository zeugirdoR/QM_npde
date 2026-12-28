"""Independent random-unitary and entanglement tests; no population labels used."""
from itertools import product
import numpy as np
from math import sqrt
from scipy.linalg import expm
import bath
from analysis import bounds
from roots import Grid

def E(s,rho):
    # Exact averaged density matrix channel sending mode i to its own record.
    out=s[:,None]*rho*s[None,:]
    np.fill_diagonal(out,np.diag(rho))
    return out

def signs(M):
    return np.array(list(product((-1.,1.),repeat=M)))

def classical(s,rho):
    # Independent binary signs of mean s, sum probability-weighted unitaries.
    xi=signs(len(s))
    weights=((1+xi*s)/2).prod(axis=1)
    assert abs(weights.sum()-1)<1.e-12
    return sum(w*(z[:,None]*rho*z[None,:]) for z,w in zip(xi,weights))

def local(m,ops):
    A=np.array([[1.]])
    for j in reversed(range(m)):A=np.kron(A,ops.get(j,np.eye(2)))
    return A

def check_layers():
    X=np.array([[0,1],[1,0]]); Z=np.diag([1.,-1.]);Y=np.array([[0,-1j],[1j,0]])
    rng=np.random.default_rng(7654)
    g=Grid(3,1);M=g.M;m=g.m
    n=np.array([4,2,45,2,1,16,2,104]);c=bath.F(g,'walsh',bath.pilot(n))
    F=np.stack([bath.F(g,'walsh',e) for e in np.eye(M)])
    # Noncommuting, interacting terms with a fresh record after each unitary.
    A=sum((.5+.13*j)*local(m,{j:X}) for j in range(m))
    B=sum((.2+.22*j)*local(m,{j:Z,(j+1)%m:Z}) for j in range(m))
    B=B+.47*local(m,{0:X,2:Y})
    print('Ising test commutator norm',np.linalg.norm(A@B-B@A))
    rho=np.outer(c,c.conj());stoch=rho.copy()
    # Maintain independently sampled pure-state trajectories.
    R=16384;vectors=np.tile(c,(R,1)).astype(complex)
    for i in range(6):
        U=expm(-1j*(.25+.075*i)*B)@expm(-1j*.31*A)
        s=bath.survival(abs(c)**2,50+11*i,4)
        rho=E(s,U@rho@U.conj().T)
        stoch=classical(s,U@stoch@U.conj().T)
        vectors=(vectors@U.T)*np.where(rng.random((R,M))<(1+s)/2,1,-1)
        p=np.diag(F.T@rho@F).real
        pmc=(abs(vectors@F)**2).mean(0)
        diff=np.max(abs(rho-stoch));tv=np.sum(abs(p-pmc))/2
        print('Layer, max exact error, TV of 16384 random trajectories',i+1,diff,tv)
        assert diff<1.e-12 and abs(p.sum()-1)<1.e-12 and tv<.02

def verify():
    rng=np.random.default_rng(854973)
    errs=[];num=0
    for g in (Grid(2,1),Grid(2,2),Grid(2,3),Grid(3,2),Grid(1,4)):
        for basis in bath.BASES:
            M=g.M;W=np.stack([bath.F(g,basis,v,True) for v in np.eye(M)],axis=1)
            assert np.max(abs(W@W.conj().T-np.eye(M)))<1.e-11
            for j in range(4):
                n=rng.integers(0,400,M)
                c=bath.F(g,basis,bath.pilot(n));s=bath.survival(abs(c)**2,10**rng.uniform(-1,5))
                rho=E(s,np.outer(c,c.conj()))
                p=np.diag(W@rho@W.conj().T).real
                a=bath.law(g,basis,c,s)
                errs.append(max(abs(p-a)))
                values=np.linalg.eigvalsh(rho)[::-1]
                chi=np.searchsorted(np.cumsum(values),.99)+1
                lo,hi=bounds(c,s)
                assert lo<=chi<=hi
                num+=1
    print('Independent dense checks, max density error and ranks checked',len(errs),max(errs),num)
    assert max(errs)<1.e-11
    # A separated example, not included in population fitting: exact delta input
    # yields a uniform Fourier mode law. At Lambda=M the non-DC retention is constant.
    print('Stress m, M, von Neumann entropy in bits, chi99, probability at origin, TV to uniform')
    for m in (2,4,8,12,16):
        M=2**m;g=bath.survival(np.array([0.,1./M]),M)[1]
        T=np.array([[1.,g*sqrt(M-1)],[g*sqrt(M-1),1+(M-2)*g*g]])/M
        ev=np.sort(np.r_[np.linalg.eigvalsh(T),np.full(M-2,(1-g*g)/M)])[::-1]
        chi=np.searchsorted(np.cumsum(ev),.99)+1
        entropy=-np.sum(ev*np.log2(ev))
        p0=(g+(1-g)/M)**2+(M-1)*(1-g*g)/M**2
        print(m,M,entropy,chi,p0,p0-1/M)
        assert abs(ev.sum()-1)<1.e-12
    check_layers()
if __name__=='__main__':verify()
