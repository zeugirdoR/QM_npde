"""Open XX+YY array and a fresh boundary ancilla. Run with Python 3, NumPy, SciPy."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from math import sqrt,asin,ceil,log
from scipy.linalg import expm
from pathlib import Path
import json
Q=.37
G=.6

def angles(K):
    return .8+.15*np.sin(1.7*np.arange(K-1)+.1)

def propagators(K,perm=False):
    E=np.eye(K,dtype=complex);O=E.copy()
    for j,t in enumerate(np.full(K-1,np.pi/2) if perm else angles(K)):
        c=np.cos(t);s=-1j*np.sin(t)
        B=(E,O)[j%2]
        B[j:j+2,j:j+2]=[[c,s],[s,c]]
    U=O@E
    d=np.ones(K);d[0]=sqrt(1-G)
    return d[:,None]*U,d[:,None]**2*(abs(O)**2@abs(E)**2)

def evolve(A,C,q):
    B=A@C@A.conj().T;B[0,0]+=G*q
    return B

def deficit(A,t,classical=False):
    B=np.linalg.matrix_power(A,t)
    return float((B.sum() if classical else np.vdot(B,B).real)/len(A))

def clock(A,tol,classical=False):
    l=0;u=1
    while deficit(A,u,classical)>tol+1.e-13:u*=2
    while u-l>1:
        c=(l+u)//2
        if deficit(A,c,classical)>tol+1.e-13:l=c
        else:u=c
    return u

def conveyor(K,t):
    a,r=divmod(t,K)
    return (1-G)**a*(1-G*r/K)

def gains(A,t):
    K=len(A);v=np.eye(K,dtype=complex)[:,0];w=[]
    for _ in range(t):
        w.append(G*np.vdot(v,v).real/K)
        v=A@v
    return np.array(w)

def sample(C,rng=None,forced=None):
    """Exact conditional draw for the occupation law of a gauge-invariant Gaussian state."""
    x=0;p=1.;K=len(C)
    if forced is None and rng is None:raise ValueError('supply an RNG or a forced word')
    for j in range(K):
        u=float(C[0,0].real)
        if not -1.e-9<=u<=1.+1.e-9:raise ArithmeticError(u)
        u=np.clip(u,0.,1.)
        bit=int(rng.random()<u) if forced is None else (forced>>(K-1-j))&1
        prob=u if bit else 1.-u
        if prob<=0.:return forced,0.
        p*=prob;x=(x<<1)+bit
        w=C[1:,0]
        C=C[1:,1:]+(1-2*bit)*np.outer(w,w.conj())/prob
    return x,float(p)

def pair(C,i):
    a=C[i,i].real;b=C[i+1,i+1].real;c=C[i,i+1]
    d=a*b-abs(c)**2
    return np.array([[1-a-b+d,0,0,0],[0,b-d,c.conjugate(),0],[0,c,a-d,0],[0,0,0,d]],complex)

def negativity(R):
    ev=np.linalg.eigvalsh(R.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4))
    return float(-np.minimum(0.,ev).sum())

def dense_tools(K):
    # Construct the spin unitaries independently from the Pauli operators.
    X=np.array([[0.,1.],[1.,0.]])
    Y=np.array([[0.,-1j],[1j,0.]])
    Z=np.diag([1.,-1.]);sm=(X+1j*Y)/2
    def local(t):
        return expm(-.5j*t*(np.kron(X,X)+np.kron(Y,Y)))
    M=1<<K
    layers=[]
    for parity in (0,1):
        L=np.eye(M,dtype=complex)
        for j in range(parity,K-1,2):
            gate=np.kron(np.eye(1<<j),np.kron(local(angles(K)[j]),np.eye(1<<(K-j-2))))
            L=gate@L
        layers.append(L)
    V=np.kron(local(asin(sqrt(G))),np.eye(M//2))
    F=[]
    for j in range(K):
        c=np.array([[1.]])
        for l in range(K):c=np.kron(c,Z if l<j else (sm if l==j else np.eye(2)))
        F.append(c)
    ops=np.array([[F[j].conj().T@F[i] for j in range(K)] for i in range(K)])
    def cov(rho):return np.einsum('ijab,ba->ij',ops,rho)
    def step(rho,q,dephase=False):
        for U in layers:
            rho=U@rho@U.conj().T
            if dephase:rho=np.diag(np.diag(rho))
        joint=V@np.kron(np.diag([1.-q,q]),rho)@V.conj().T
        return joint[:M,:M]+joint[M:,M:]
    def middle(rho):
        return np.einsum('aibajb->ij',rho.reshape(2,4,M//8,2,4,M//8))
    return step,cov,middle

def check():
    errors={k:0. for k in ('cov','stationary','paired','dephased','all_shots','stream','arbitrary','negativity')}
    def add(k,a,b):errors[k]=max(errors[k],float(np.max(abs(a-b))))
    rng=np.random.default_rng(5512)
    for K in (3,4,5,6):
        M=1<<K;A,B=propagators(K);step,cov,middle=dense_tools(K)
        sigma=np.ones((1,1))
        for _ in range(K):sigma=np.kron(sigma,np.diag([1-Q,Q]))
        add('stationary',step(sigma,Q),sigma)
        X=rng.normal(size=(M,3))+1j*rng.normal(size=(M,3));rho=X@X.conj().T;rho/=np.trace(rho)
        add('arbitrary',cov(step(rho,Q)),evolve(A,cov(rho),Q))
        C=np.zeros((K,K),complex);rho=np.zeros((M,M),complex);rho[0,0]=1.
        S=rho.copy();v=np.zeros(K)
        for t in range(1,19):
            C=evolve(A,C,Q);rho=step(rho,Q);add('cov',cov(rho),C)
            S=step(S,Q,True);v=B@v;v[0]+=G*Q
            add('dephased',np.diag(cov(S)),v)
            add('paired',middle(rho),pair(C,1))
            if t==2:
                p=G*Q*np.sin(angles(K)[0])**2;ang=angles(K)[1]
                exact=(sqrt((1-p)**2+(p*np.sin(2*ang))**2)-(1-p))/2
                add('negativity',negativity(middle(rho)),exact)
                assert exact>0
            if t in (1,2,3,7,18):
                probs=[sample(C,forced=i)[1] for i in range(M)]
                add('all_shots',np.diag(rho),probs)
        obs=rng.integers(0,2,24)
        rho=np.zeros((M,M),complex);rho[0,0]=1.
        for z in obs:rho=step(rho,z)
        add('stream',np.trace(cov(rho)).real/K,gains(A,len(obs))@obs[::-1])
    print('Dense spin checks for K=3,4,5,6 and 18 steps',errors)
    assert max(errors.values())<2.e-11
    return errors

def run():
    errors=check()
    rows=[]
    print('K periods to 50%,90%,99% of stationary mean, each ordered coherent / dephased / permutation, determinant 99% lower, ESS at coherent 99%, negativity t=2, peak pair negativity t=1..32')
    for K in (3,4,6,8,12,16,24,32,48,64):
        A,B=propagators(K);AP,BP=propagators(K,True)
        out=dict(K=K,rho=float(max(abs(np.linalg.eigvals(A)))))
        assert out['rho']<1.
        for label,tol in [('50',.5),('90',.1),('99',.01)]:
            a,b,c=clock(A,tol),clock(B,tol,True),clock(BP,tol,True)
            assert abs(deficit(AP,c)-conveyor(K,c))<1.e-10
            assert conveyor(K,c)<=tol+1.e-12 and conveyor(K,c-1)>tol-1.e-12
            out['t'+label]=[a,b,c]
        out['lower99']=ceil(K*log(.01)/log(1-G))
        t=out['t99'][0];w=gains(A,t)
        assert abs(w.sum()-(1.-deficit(A,t)))<1.e-9
        out['effective_samples']=float(w.sum()**2/(w@w))
        out['deficit99']=deficit(A,t)
        C=np.zeros((K,K),complex);peak=0.
        for it in range(1,33):
            C=evolve(A,C,Q)
            if it==2:out['pair12neg2']=negativity(pair(C,1))
            peak=max(peak,max(negativity(pair(C,j)) for j in range(K-1)))
        out['peakneg']=peak
        print(K,*out['t50'],*out['t90'],*out['t99'],out['lower99'],'%.3f %.8f %.8f'%(out['effective_samples'],out['pair12neg2'],peak))
        rows.append(out)
    Path('network.json').write_text(json.dumps(dict(gamma=G,q=Q,errors=errors,rows=rows),indent=1))
    rng=np.random.default_rng(8461)
    E=np.linalg.matrix_power(A,rows[-1]['t99'][0]);C=Q*(np.eye(K)-E@E.conj().T)
    draws=np.array([sample(C,rng)[0].bit_count()/K for _ in range(256)])
    print('K=64 all-outcome conditional sampling, 256 words. Mean fraction, SE, exact fraction',draws.mean(),draws.std(ddof=1)/sqrt(len(draws)),np.trace(C).real/K)
    assert abs(draws.mean()-np.trace(C).real/K)<5*draws.std(ddof=1)/sqrt(len(draws))

if __name__=='__main__':run()
