"""Two access models for one fitted density. This is a classical simulator.
The coherent branch uses the same pair gates at L=I. Its phase estimation
is simulated in the exact two-dimensional Grover invariant subspace after
verifying several full-register iterates. No speedup is claimed for Python.
"""
import numpy as np
from dynamics import basis,coins,pilot,limit

def estimate_direct(rho,B,copies,reps=512,seed=123):
    """Ordinary two-setting readout, then compute the 2D shape classically."""
    rng=np.random.default_rng(seed)
    U=np.eye(4)
    U[1:3,1:3]=np.array([[1,1],[1,-1]])/np.sqrt(2)
    def counts(r,n):
        v=np.maximum(0,np.diag(r))
        return rng.multinomial(n,v/v.sum(),size=reps)/n
    p=counts(rho,copies//2)
    q=counts(U@rho@U.T,copies-copies//2)
    A=np.zeros((reps,2,2))
    A[:,0,0]=2*p[:,1]-p[:,0]
    A[:,1,1]=2*p[:,2]-p[:,0]
    A[:,0,1]=A[:,1,0]=q[:,1]-q[:,2]
    lam,V=np.linalg.eigh(A)
    lam=np.maximum(abs(lam),1e-13)
    g=lam/np.sqrt(np.prod(lam,axis=1))[:,None]
    G=(V*g[:,None,:])@V.transpose(0,2,1)
    target=limit(B)
    err=np.linalg.norm(G-target,axis=(1,2))/np.linalg.norm(target)
    return np.median(err)

def density(p):
    g=np.sqrt((3-2*p)/(1+2*p))
    return (3/np.pi)*(1-g/2)**2

def derivative(p):
    g=np.sqrt((3-2*p)/(1+2*p))
    return (3/np.pi)*g*(1-g/2)*(1/(3-2*p)+1/(1+2*p))

def initial_pair(bits):
    """Purified pilot states with a row address and the two coin ancillas.
    Returns the prepared pair amplitudes and the even-parity flag mask.
    """
    n=len(bits)
    a=np.zeros((n,8))
    a[:,0]=np.sqrt(.75)
    a[np.arange(n),np.where(bits,1,2)]=.5
    a/=np.sqrt(n)
    y=a@coins(np.eye(2),2.).T
    w=a@coins(np.diag([1.,-1.]),2.).T
    state=np.kron(y.ravel(),w.ravel())
    signs=np.tile(np.repeat([1,-1],4),n)
    good=np.kron(signs,signs)>0
    return state,good

def qae_distribution(q,M):
    """Start in [sin(theta),cos(theta)] for good,bad. The Grover
    iterate rotates by 2 theta. The FFT is the final inverse QFT.
    """
    theta=np.arcsin(np.sqrt(q))
    angles=(2*np.arange(M)+1)*theta
    columns=np.column_stack([np.sin(angles),np.cos(angles)])
    prob=(abs(np.fft.fft(columns,axis=0)/M)**2).sum(axis=1)
    assert np.isclose(prob.sum(),1.)
    estimate=np.sin(np.pi*np.arange(M)/M)**2
    return estimate,prob

def check_shape_information():
    # Verify using pilot-gate parity means, with no eigenvectors of B
    # provided to the gates. Physical B is used only for checking.
    rng=np.random.default_rng(48)
    max_error=0.
    for d in (2,3,4,6):
        w=rng.normal(size=(50,d+2))
        rho=w.T@w/np.sum(w*w)
        B=2*rho[1:-1,1:-1]-rho[0,0]*np.eye(d)
        def sign(A):
            V=coins(A,d)[:,:d+2]
            p=np.diag(V@rho@V.T)
            return p[:d+2].sum()-p[d+2:].sum()
        s=sign(np.eye(d))
        D=s*s/d*np.eye(d)
        for E in basis(d):
            D+=s*sign(E)*E
        max_error=max(max_error,np.max(abs(D-np.trace(B)*B/d**2)))
    assert max_error<1e-13
    print('General parity reconstruction max. discrepancy %.3g'%max_error)

def main():
    check_shape_information()
    print('Direct two-basis readout. Median relative metric errors for 512 trials')
    for i,(name,pars) in enumerate([('peak',(.75,0.,.25,.43)),('mixed',(.4,.55,.05,.43))]):
        rho,B=pilot(*pars)
        for n in (5120,81920,1310720):
            print(name,n,'%.6f'%estimate_direct(rho,B,n,seed=610+i))
    # Verify the same pair preparation used by the autonomous rule, with
    # a rescaled Z direction and two independent coherent row addresses.
    maxerr=0.
    for ones in (5,8,11):
        bits=np.arange(16)<ones
        p=bits.mean()
        psi,good=initial_pair(bits)
        q=np.sum(psi[good]**2)
        assert np.isclose(q,9/16-p/8) and np.isclose(psi@psi,1.)
        theta=np.arcsin(np.sqrt(q))
        v=psi.copy()
        full=[]
        for k in range(32):
            full.append(v.copy())
            pred=np.sin((2*k+1)*theta)**2
            maxerr=max(maxerr,abs(pred-np.sum(v[good]**2)))
            v[good]*=-1
            v=2*(psi@v)*psi-v
        p_full=(abs(np.fft.fft(np.stack(full),axis=0)/32)**2).sum(axis=1)
        np.testing.assert_allclose(p_full,qae_distribution(q,32)[1],atol=1.e-11)
    assert maxerr<1.e-11
    print('Largest full-register Grover probability discrepancy: %.3g'%maxerr)
    x=np.linspace(.25,.75,201)
    assert derivative(x).min()>.43 and derivative(x).max()<.6
    print('Ideal equivalent pairs. M controls phase resolution, inverse calls counted separately.')
    print('M, error tolerance 16/M, smallest success across 201 fractions')
    for M in (512,1024,2048,4096):
        success=[]
        for p in x:
            q=9/16-p/8
            qhat,probs=qae_distribution(q,M)
            phat=np.clip(4.5-8*qhat,.25,.75)
            err=abs(density(phat)-density(p))
            success.append(probs[err<=16/M].sum())
        print(M,16/M,'%.6f'%min(success))
        assert min(success)>.80

if __name__=='__main__': main()
