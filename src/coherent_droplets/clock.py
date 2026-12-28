"""A fixed clock Hamiltonian and a separate accuracy/cost check.
Time is expressed with hbar = Omega = 1. No clock time or outcome
is filtered. A sign-register compression makes the small test affordable.
"""
import numpy as np
from scipy import sparse as sp
from scipy.linalg import expm,hadamard,block_diag
from scipy.sparse.linalg import expm_multiply

def rot(q):
    a,b=np.sqrt(q),np.sqrt(1-q)
    return np.array([[a,-b],[b,a]])

def paired(bits):
    """For each axis, compile the prior sign qubit with its address.
    The first sign has fixed mean -1/2. The second has mean +/-1/4.
    Positive and negative offsets within each axis give identical laws.
    At fixed address the sign probabilities are those of the full pilots.
    This is an equivalent preparation for the parity and Grover readouts.
    """
    n=len(bits)
    H=np.kron(hadamard(n)/np.sqrt(n),np.eye(2))
    U=block_diag(*[rot(.25) for _ in bits])@H
    V=block_diag(*[rot(.625 if b else .375) for b in bits])@H
    A=np.kron(U,V)
    parity=np.kron(np.tile([1.,-1.],n),np.tile([1.,-1.],n))
    return A,parity>0

def phat(y,M):
    return np.clip(4.5-8*np.sin(np.pi*y/M)**2,.25,.75)

def metric(p):
    return np.sqrt((3-2*p)/(1+2*p))

def f(p):
    return 3/np.pi*(1-metric(p)/2)**2

def squeeze(g,n):
    # exp[-log(g)(a_1^dagger^2 - a_1^2)/4] and its inverse on mode 2.
    a=np.diag(np.sqrt(np.arange(1,n)),1)
    V=expm(-np.log(g)*((a.T@a.T)-(a@a))/4)
    return np.kron(V,V.T)

def qae(q,M):
    # Exact Grover-plane simulation, including both eigenphases.
    u=(2*np.arange(M)+1)*np.arcsin(np.sqrt(q))
    w=np.stack([np.sin(u),np.cos(u)],axis=1)
    return np.sum(abs(np.fft.fft(w,axis=0)/M)**2,axis=1)

def static_check(bits,M=8,n=3):
    A,good=paired(bits)
    a=len(A)
    I=sp.eye(a,format='csr')
    J=sp.eye(M,format='csr')
    W=sp.eye(n*n,format='csr')
    full=M*a*n*n
    def embed(V): return sp.kron(V,W,format='csr')
    def pilot(V): return embed(sp.kron(J,V,format='csr'))
    def ctrl(mask,V): return embed(sp.kron(J-sp.diags(mask),I)+sp.kron(sp.diags(mask),V))
    F=np.fft.fft(np.eye(M),axis=0)/np.sqrt(M)
    stages=[embed(sp.kron(F.conj().T,I)),pilot(A)]
    reflect=sp.diags(np.r_[1.,-np.ones(a-1)])
    flag=sp.diags(1-2*good.astype(float))
    # A controlled Grover iterate includes the inverse and forward pair gates.
    for k in range(1,M):
        mask=(np.arange(M)>=k).astype(float)
        stages.extend([ctrl(mask,flag),pilot(A.T),ctrl(mask,reflect),pilot(A)])
    stages.append(embed(sp.kron(F,I)))
    # Keep every phase label, including those outside the promise.
    stages.append(sp.block_diag([sp.kron(I,squeeze(metric(phat(y,M)),n))
                                 for y in range(M)],format='csr'))
    L=len(stages)
    initial=np.zeros(full,dtype=complex)
    initial[0]=1
    ref=initial
    # Build the entire sparse Hamiltonian, not just its endpoint formula.
    hops=[]
    for k,U in enumerate(stages):
        ref=U@ref
        V=U.tocsr()
        V.eliminate_zeros()
        hops.append(np.sqrt((k+1)*(L-k))/L*V)
    hop=sp.block_diag(hops,format='csr')
    down=sp.vstack([sp.csr_matrix((full,L*full)),hop],format='csr')
    down=sp.hstack([down,sp.csr_matrix(((L+1)*full,full))],format='csr')
    H=down+down.conj().T
    T=np.pi*L/2
    v=np.zeros(H.shape[0],dtype=complex)
    v[0]=1
    out=expm_multiply((-1j*T)*H,v).reshape(L+1,full)
    ideal=np.zeros_like(out)
    ideal[-1]=(-1j)**L*ref
    err=np.linalg.norm(out-ideal)
    # Full unconditional distribution, including any early-clock amplitude.
    probs=(abs(out.reshape(L+1,M,a,n*n))**2).sum(axis=(0,2,3))
    q=np.sum(A[good,0]**2)
    assert np.isclose(q,9/16-np.mean(bits)/8)
    assert np.allclose(probs,qae(q,M),atol=1.e-10)
    print('Clock program L',L,'dimension',H.shape[0],'T %.7g'%T)
    print('Total probability %.14f. Clock endpoint probability %.14f.'%(
           np.sum(abs(out)**2),np.sum(abs(out[-1])**2)))
    print('Whole-state discrepancy %.3g. All-label law discrepancy %.3g.'%(err,max(abs(probs-qae(q,M)))))
    assert err<1.e-9 and np.isclose(probs.sum(),1)
    return probs

def costs():
    # Worst success on a grid; proof uses the amplitude-estimation theorem.
    print('Resolution M | general pair row preps incl. inverses | abs f error target | minimum probability')
    for M in (512,1024,2048,4096):
        values=f(phat(np.arange(M),M))
        success=[]
        for p in np.linspace(.25,.75,201):
            dist=qae(9/16-p/8,M)
            assert abs(dist.sum()-1)<1.e-11
            success.append(np.sum(dist[abs(values-f(p))<=16/M]))
        print('%6d %8d %.8f %.7f'%(M,4*M-2,16/M,min(success)))
        assert min(success)>.80
    print('The first axis response is known here and can be hardwired.')
    print('Direct axis counting is also possible with the same asymptotic speedup.')
if __name__=='__main__':
    static_check(np.array([0,0,1,0]))
    costs()
