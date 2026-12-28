"""Reflection-free echo on a two-mode physical source and a 2D target.
This is a numerical simulation in dimensionless rotating-frame units.
Source parameters occur in the local evolution only. The pulse list is fixed.
"""
import numpy as np
from scipy import sparse as sp
from scipy.linalg import expm
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
I=np.eye(2)
plus=np.array([1.,1j])/np.sqrt(2)
r=2-np.sqrt(3.)

def source(theta,phi):
    # The on-site Hamiltonian over one interval in units hbar/tau.
    return expm(-1j*theta*(np.cos(phi)*X-np.sin(phi)*Z))

def harmonics(K):
    if K<1 or K%2!=1: raise ValueError('Use a positive odd cutoff')
    return [(k,2*(-1)**((k-1)//2)*r**k/k) for k in range(1,K+1,2)]

def schedule(K,m):
    """Each tuple calls U^k, a local spin-dependent squeeze and U^(-k).
    Optional local Y pulses enclose the tuple. Both source directions count.
    """
    if m<1: raise ValueError('Use a positive repetition count')
    steps=[]
    for k,c in harmonics(K):
        terms=[(0,0),(0,1),(1,0),(1,1)]
        seq=terms+terms[-2::-1]
        for _ in range(m):
            for l,(a,flip) in enumerate(seq):
                steps.append((k,a,flip,(1 if l==3 else .5)*c/(2*m)))
    return steps

def reference(theta,phi):
    # Independent analytic formula for evaluation. Not used by the controller.
    t=.5*np.sin(2*theta)
    N=np.cos(phi)*Z+np.sin(phi)*X
    B=-.5*(I-t*N)
    G=-B/np.sqrt(np.linalg.det(B))
    return t,N,G

def generators(n):
    # Anti-Hermitian position-space generators -i Q_Z and -i Q_X.
    grid=np.linspace(-1.65,1.65,n)
    dx=grid[1]-grid[0]
    a,b=np.meshgrid(grid,grid,indexing='ij')
    xy=np.stack([a.ravel(),b.ravel()],axis=1)
    eye=sp.eye(n,format='csr')
    d=sp.diags([-np.ones(n-1),np.ones(n-1)],[-1,1])/(2*dx)
    ds=[sp.kron(d,eye,format='csr'),sp.kron(eye,d,format='csr')]
    xs=[sp.diags(xy[:,j]) for j in (0,1)]
    A=[sum(-E[i,j]*(xs[i]@ds[j]+ds[j]@xs[i])*.25
           for i in (0,1) for j in (0,1) if E[i,j]!=0).tocsr() for E in (Z,X)]
    assert all(sp.linalg.norm(G+G.T)<1.e-11 for G in A)
    return xy,A

def root(xy,G):
    v=np.maximum(0.,1.-np.sum((xy@G)*xy,axis=1))
    return v/np.linalg.norm(v)

def kick(psi,A,B,angle):
    """Apply exp(angle A tensor B), with both spin branches. B^2=I.
    Evaluate by Taylor action with small substeps. The grid can be refined.
    """
    bound=abs(angle)*abs(A).sum(axis=1).max()
    parts=max(1,int(np.ceil(bound/1.7)))
    for _ in range(parts):
        term=psi
        accum=psi.copy()
        for j in range(1,50):
            term=(A@term)@B.T*(angle/(parts*j))
            accum+=term
            if np.vdot(term,term).real<1.e-30: break
        else: raise AssertionError('Taylor term limit exceeded')
        psi=accum
    return psi

def ports(U,k):
    U_k=np.linalg.matrix_power(U,k)
    return [U_k.conj().T@B@U_k for B in (Z,X)]

def simulate(U,steps,xy,A):
    # No classical angle estimation. The observed states are not read.
    psi=root(xy,I)[:,None]*plus[None,:]
    cache={k:ports(U,k) for k in set(s[0] for s in steps)}
    for k,a,flip,angle in steps:
        B=cache[k][a]
        if flip: B=Y@B@Y
        psi=kick(psi,A[a],B,angle)
    return psi

def check_run(theta,phi,K,m,n):
    U=source(theta,phi)
    xy,A=generators(n)
    steps=schedule(K,m)
    psi=simulate(U,steps,xy,A)
    t,N,G=reference(theta,phi)
    for k,c in harmonics(K):
        for a,B in enumerate(ports(U,k)):
            coef=np.sin(2*k*theta)*[np.cos(phi),np.sin(phi)][a]
            assert np.allclose((B+Y@B@Y)/2,coef*Y,atol=1.e-12)
    # Compare product formula against an exact exponential on the same grid.
    S=sum(c*np.sin(2*k*theta) for k,c in harmonics(K))
    ideal_grid=kick(root(xy,I)[:,None]*plus[None,:],np.cos(phi)*A[0]+np.sin(phi)*A[1],Y,S)
    error=np.linalg.norm(psi-ideal_grid)
    prob=np.sum(abs(psi)**2,axis=1)
    leak=np.linalg.norm(psi@plus)**2
    fidelity=abs(np.vdot(root(xy,G)[:,None]*plus[None,:],psi))**2
    Grec=np.linalg.inv(8*((xy.T*prob)@xy))
    rel=np.linalg.norm(Grec-G)/np.linalg.norm(G)
    assert abs(prob.sum()-1)<2.e-10
    # Joint fidelity and probability density retain both branches.
    return (2*sum(s[0] for s in steps),len(steps),error,leak,fidelity,rel,prob.sum())

def fourier_check():
    theta=np.linspace(-np.pi/12,np.pi/12,4001)
    print('K, maximum spectral error on 4001 strengths, uniform analytic bound')
    for K in (1,3,5,7,9):
        L=sum(c*np.sin(2*k*theta) for k,c in harmonics(K))
        err=max(abs(L-np.arctanh(.5*np.sin(2*theta))))
        bound=2*r**(K+2)/((K+2)*(1-r*r))
        assert err<=bound+1.e-14
        print('%2d  %.8g  %.8g'%(K,err,bound))

if __name__=='__main__':
    fourier_check()
    print('theta phi K m grid | source intervals, kicks, split error, spin leakage, joint fidelity, metric error, norm^2')
    for th,ph,n,m in [(.235,.81,65,1),(.235,.81,65,2),(.235,.81,65,4),
                      (.235,.81,65,8),(.235,.81,129,8),(-.25,1.19,129,8),(.17,2.3,129,8)]:
        vals=check_run(th,ph,7,m,n)
        print('%.3f %.2f 7 %d %d | %d %d %.7g %.7g %.9f %.7g %.12f'%(th,ph,m,n,*vals),flush=True)
        if m==8: assert vals[-3]>.998 and vals[-2]<.02
