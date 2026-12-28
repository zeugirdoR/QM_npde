"""Independent full-space persistent-memory stress test. Uses only NumPy.
Run 'python3 ladder.py'. No QPU and no branch rejection. Zero-based qubit labels.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from time import perf_counter
from math import pi, sqrt

def convention(m):
    """Dimensionless pulse areas. All pulses are exp(-i times generator)."""
    j=np.arange(m)
    # S and E, respectively. Values are fixed in every period and every data set.
    ys=.31+.09*np.sin(1.17*j+.2)
    ye=.47+.13*np.cos(1.49*j+.5)
    zs=.29+.05*np.cos(.81*j+.6)
    ze=-.41+.12*np.sin(1.82*j+.7)
    js=.24+.07*np.sin(1.61*j[:-1]+.7)
    je=.56+.09*np.cos(1.23*j[:-1]+.3)
    xx=.53+.11*np.sin(1.43*j+.9)
    return ys,ye,zs,ze,js,je,xx

def pilot(m,polarity=1):
    """One binned two-dimensional periodic density and its root histogram."""
    assert m%2==0
    B=1<<(m//2)
    i=np.arange(B*B)
    x,y=((i%B)+.5)/B,((i//B)+.5)/B
    # Exact cell integrals of 1 + polarity*.82 cos(2pi(y-x)) + .13 cos(2pi(x+2y)).
    f=(1+polarity*.82*np.sinc(1/B)**2*np.cos(2*pi*(y-x))
       +.13*np.sinc(1/B)*np.sinc(2/B)*np.cos(2*pi*(x+2*y)))/(B*B)
    assert min(f)>0 and abs(f.sum()-1)<1e-13
    n=np.random.default_rng(4711+31*m+polarity).multinomial(4096,f)
    return np.sqrt((n+.01)/(4096+.01*B*B)),f

def ry(A,j,t):
    size=1<<j
    B=A.reshape(-1,2,size)
    a=B[:,0,:].copy()
    b=B[:,1,:]
    B[:,0,:]=np.cos(t)*a-np.sin(t)*b
    B[:,1,:]=np.sin(t)*a+np.cos(t)*b

class Ladder:
    def __init__(self,m):
        self.m=m
        self.M=M=1<<m
        ys,ye,zs,ze,js,je,xx=convention(m)
        self.field=np.concatenate([ye,ys])  # E is the low register.
        self.xx=xx
        ids=np.arange(M)
        z=1.-2*((ids[:,None]>>np.arange(m))&1)
        zz=z[:,1:]*z[:,:-1]
        self.s=np.exp(-1j*(z@zs+zz@js))
        self.e=np.exp(-1j*(z@ze+zz@je))
        self.swap=[ids^(1<<j) for j in range(m)]
    def run(self,x,rounds,env=None):
        M=self.M
        if env is None:
            env=np.zeros(M)
            env[0]=1.
        A=np.outer(x,env).astype(complex)
        for _ in range(rounds):
            for j,t in enumerate(self.field):
                ry(A,j,t)
            A*=self.s[:,None]
            A*=self.e[None,:]
            for c,perm in zip(self.xx,self.swap):
                # The Pauli product flips both bits, including their reverse transitions.
                B=A[np.ix_(perm,perm)]
                A*=np.cos(c)
                A-=1j*np.sin(c)*B
        assert abs(np.vdot(A,A).real-np.vdot(x,x).real*np.vdot(env,env).real)<1.e-11
        return A

def dense_check():
    # Independent dense Pauli construction on 2 + 2 qubits.
    m=2
    D=1<<(2*m)
    I=np.eye(2)
    X=np.array([[0.,1.],[1.,0.]])
    Z=np.diag([1.,-1.])
    Y=1j*X@Z
    def op(P,k):
        return np.kron(np.eye(1<<(2*m-1-k)),np.kron(P,np.eye(1<<k)))
    ys,ye,zs,ze,js,je,xx=convention(m)
    U=np.eye(D,dtype=complex)
    def add(t,P):
        nonlocal U
        U=(np.cos(t)*np.eye(D)-1j*np.sin(t)*P)@U
    for d,ts in ((m,ys),(0,ye)):
        for j,t in enumerate(ts):add(t,op(Y,j+d))
    for d,ts in ((m,zs),(0,ze)):
        for j,t in enumerate(ts):add(t,op(Z,j+d))
    for d,ts in ((m,js),(0,je)):
        for j,t in enumerate(ts):add(t,op(Z,j+d)@op(Z,j+d+1))
    for j,t in enumerate(xx):
        add(t,op(X,j)@op(X,j+m))
    rng=np.random.default_rng(318)
    v,w=(rng.normal(size=(2,4))+1j*rng.normal(size=(2,4)))
    actual=Ladder(m).run(v,3,w).ravel()
    e=max(abs(actual-np.linalg.matrix_power(U,3)@np.kron(v,w)))
    assert e<1.e-12
    print('Independent dense 2+2 check, maximum complex error',format(e,'.4g'))

def prob(A):
    return np.sum(abs(A)**2,axis=1)

def tv(a,b):
    assert max(abs(a.sum()-1),abs(b.sum()-1))<1.e-11
    return .5*np.abs(a-b).sum()

def H(a,b):
    return np.linalg.norm(np.sqrt(a)-np.sqrt(b))/sqrt(2)

def witness():
    m=4
    box=Ladder(m)
    M=box.M
    x=pilot(m)[0]
    y=pilot(m,-1)[0]
    u=np.ones(M)/sqrt(M)
    # Trace S after three periods. Each row of A is an unnormalized E ket.
    # Prepare the same u for both histories, and sum all branches after three more.
    A=box.run(x,3)
    B=box.run(y,3)
    def finish(C):
        return sum(prob(box.run(u,3,row)) for row in C)
    p=finish(A)
    q=finish(B)
    r=finish(np.diag(np.sqrt(np.sum(abs(A)**2,axis=0))))
    print('4+4 causal break, TV of outputs for distinct prior inputs',format(tv(p,q),'.9g'))
    print('4+4 causal break, TV with versus without memory dephasing',format(tv(p,r),'.9g'))
    assert min(tv(p,q),tv(p,r))>1e-6
    for t in (1,6):
        mix=sum(prob(box.run(e,t)) for e in np.eye(M))/M
        delta=tv(mix,np.ones(M)/M)
        print('4+4 maximally mixed input, output TV to uniform at T =',t,format(delta,'.9g'))
        assert delta<1.e-12 if t==1 else delta>1.e-6

def study(m,T=6):
    box=Ladder(m)
    M=box.M
    x,f=pilot(m)
    # Measure evolution and exact readout only. Diagonalization is a separate diagnostic.
    start=perf_counter()
    A=box.run(x,T)
    q=prob(A)
    ms=(perf_counter()-start)*1000
    lam=np.linalg.svd(A,compute_uv=False)**2
    j=int(1+np.searchsorted(np.cumsum(lam),.99))
    ent=float(-sum(v*np.log2(v) for v in lam if v>0))
    leakage=np.sum(abs(A[1:,1:])**2)
    assert abs(q.sum()-1)<1.e-11 and abs(lam.sum()-1)<1.e-11
    counts=np.random.default_rng(9002+m).multinomial(65536,q/q.sum())
    assert counts.sum()==65536
    print(f'{m:2d} {M:4d} {A.nbytes/2**20:8.4f} {ms:10.3f} {ent:10.6f} {j:4d} {leakage:.6f} {H(f,x*x):.6f} {H(f,q):.6f} {H(f,counts/65536):.6f} {tv(q,counts/65536):.6f}')

if __name__=='__main__':
    dense_check()
    witness()
    print('m M state_MiB CPU_ms entropy_bits chi_99 outside_axes H_pilot H_ladder H_shots TV_sampling')
    for m in (4,6,8,10):study(m)
