"""A fixed, measurement-free collision rule and its classical verification.

For a pilot register rho ordered as [slack, coordinates..., outside], the
physical rule uses only Lambda(A) and identical fresh registers. B is used
in the simulator to contract their joint probabilities analytically. The
controller never needs B. A retained old shape/history makes each step an
isometry. Tracing histories gives the same classical stochastic process.
"""
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def basis(d):
    """Frobenius orthonormal symmetric traceless directions."""
    I=np.eye(d)
    out=[(np.outer(I[j],I[k])+np.outer(I[k],I[j]))/np.sqrt(2)
         for j in range(d) for k in range(j)]
    for r in range(1,d):
        out.append(np.diag([1.]*r+[-r]+[0.]*(d-r-1))/np.sqrt(r*(r+1)))
    return np.stack(out)

def observable(A):
    """Single pilot observable. The last port remains zero."""
    O=np.zeros((len(A)+2,len(A)+2))
    O[0,0]=-np.trace(A)
    O[1:-1,1:-1]=2*A
    return O

def coins(A,C):
    """Unitary sign-control gate on a zero ancilla and one pilot."""
    w,V=np.linalg.eigh(observable(A)/C)
    assert abs(w).max()<1+1e-10
    w=w.clip(-1,1)
    P=(V*np.sqrt((1+w)*.5))@V.T
    N=(V*np.sqrt((1-w)*.5))@V.T
    return np.block([[P,-N],[N,P]])

def verify_gate(L,rho):
    """Contract two independent pilot gates with the parity register."""
    d=len(L)
    B=2*rho[1:-1,1:-1]-rho[0,0]*np.eye(d)
    M=L@L.T
    C=max(np.trace(M),2*np.linalg.eigvalsh(M)[-1])
    size=len(rho)
    start=np.kron(np.diag([1.,0]),rho)
    errs=[]
    for E in basis(d):
        A=L@E@L.T
        V=np.kron(coins(M,C),coins(A,C))
        assert np.allclose(V.T@V,np.eye(len(V)))
        joint=V@np.kron(start,start)@V.T
        table=np.diag(joint).reshape(2,size,2,size).sum(axis=(1,3))
        parity=table[0,0]+table[1,1]-table[1,0]-table[0,1]
        ref=np.trace(M@B)*np.trace(A@B)/C**2
        errs.append(abs(parity-ref))
        assert np.isclose(table.sum(),1.) and np.isclose(parity,ref)
    return max(errs)

def detone(G):
    return G/np.exp(np.linalg.slogdet(G)[1]/len(G))

def limit(B):
    """Reference solution for spherical initial data and nonsingular signs."""
    b=np.linalg.eigvalsh(B)
    if b[0]>0 or b[-1]<0:
        return detone(B if b[0]>0 else -B)
    if b[0]<0<b[-1]:
        t=brentq(lambda v: np.sum(b/(1+v*b)),-(1-1e-10)/b[-1],-(1-1e-10)/b[0])
        return detone(np.eye(len(B))+t*B)
    raise ValueError('nonzero semidefinite curvatures need a regularizer')

def flow(B,tmax=120):
    """Integrate deterministic dynamics in rescaled time, kappa = 1."""
    d=len(B)
    def rhs(t,g):
        G=g.reshape(d,d)
        F=np.trace(np.linalg.solve(G,B))
        return (F*(B-(F/d)*G)).ravel()
    path=solve_ivp(rhs,(0,tmax),np.eye(d).ravel(),method='DOP853',
                   rtol=1e-11,atol=1e-13,t_eval=np.linspace(0,tmax,201),
                   max_step=.25)
    assert path.success
    G=path.y.T.reshape(-1,d,d)
    loss=.5*np.trace(np.linalg.inv(G)@B,axis1=1,axis2=2)**2
    assert np.max(np.diff(loss))<1.e-9
    assert np.all(np.linalg.eigvalsh(G)>0)
    assert abs(np.linalg.det(G)-1).max()<1.e-8
    return path.t,G,loss

def pilot(s,t1,t2,angle):
    """Physical pilot from two equally weighted opposing rows per axis."""
    assert np.isclose(s+t1+t2,1.)
    c,q=np.cos(angle),np.sin(angle)
    R=np.array([[c,-q],[q,c]])
    P=np.zeros((4,4))
    P[:,0]=np.sqrt(s)
    P[:,1:3]=np.sqrt(1-s)*np.array([[1.,0],[-1.,0],[0,1],[0,-1]])@R.T
    rho=P.T@np.diag(np.repeat([t1,t2],2)/(2*(1-s)))@P
    assert np.isclose(np.trace(rho),1.)
    B=2*rho[1:3,1:3]-rho[0,0]*np.eye(2)
    return rho,B

def finite(B,J,seed=74,reps=512,steps=320,eta=.25):
    """Exact reduced transition probabilities, batched for d=2.
    Use J fresh pairs for EACH of the two directions at each step.
    No diagonalization of B enters the update. Output error uses limit(B).
    """
    assert B.shape==(2,2)
    rng=np.random.default_rng(seed)
    L=np.tile(np.eye(2),(reps,1,1))
    E=basis(2)
    Gstar=limit(B)
    record={}
    for k in range(steps+1):
        M=L@L.transpose(0,2,1)
        if k in (0,20,80,steps):
            G=np.linalg.inv(M)
            errors=np.linalg.norm(G-Gstar,axis=(1,2))/np.linalg.norm(Gstar)
            record[k]=(np.median(errors),np.quantile(errors,.9))
            assert np.max(abs(np.linalg.det(G)-1))<1e-7
        if k==steps: break
        # For 2D, C = 2 lambda_max(M). A scalar function of shape only.
        C=M[:,0,0]+M[:,1,1]+np.hypot(M[:,0,0]-M[:,1,1],2*M[:,0,1])
        T=L.transpose(0,2,1)@B@L
        F=T[:,0,0]+T[:,1,1]
        bias=(F/C**2)[:,None]*np.einsum('bij,aij->ba',T,E)
        assert abs(bias).max()<=1+1e-10
        y=2*rng.binomial(J,np.clip((1+bias)/2,0,1))/J-1
        D=-.5*eta*np.einsum('ba,aij->bij',y,E)
        # D traceless symmetric, D^2 = r^2 I. Use the exact exponential.
        r=np.hypot(D[:,0,0],D[:,0,1])
        e=np.cosh(r)[:,None,None]*np.eye(2)+np.divide(np.sinh(r),r,
             out=np.ones_like(r),where=r>0)[:,None,None]*D
        L=L@e
    return record

def main():
    np.set_printoptions(precision=6,suppress=True)
    for i,(name,pars) in enumerate([('peak',(.75,0.,.25,.43)),
                                  ('mixed',(.4,.55,.05,.43))]):
        rho,B=pilot(*pars)
        print(name,'B eigenvalues',np.linalg.eigvalsh(B))
        gate_error=verify_gate(expm(np.array([[.3,.2],[.2,-.3]])),rho)
        t,G,loss=flow(B)
        a,b=np.linalg.eigvalsh(B)
        rstar=.5*np.log(abs(a/b))
        r=rstar+np.arctanh(-np.tanh(rstar)*np.exp(-2*abs(a*b)*t))
        V=np.linalg.eigh(B)[1]
        ref=(V[None,:,:]*np.stack([np.exp(r),np.exp(-r)],axis=1)[:,None,:])@V.T
        err=np.max(abs(G-ref))
        assert err<1.e-9
        print('Pilot gates discrepancy %.3g. Entire trajectory vs exact %.3g.'%(gate_error,err))
        print('G limit\n',limit(B))
        print('Squared trace / 2, start %.6g, end %.6g'%(loss[0],loss[-1]))
        for J in (4,64,1024):
            rec=finite(B,J,seed=781+i)
            print('J=%4d copies/run=%7d  rel.err median %.5f -> %.5f -> %.5f -> %.5f   final p90 %.5f'%(
                J,320*4*J,*[rec[k][0] for k in (0,20,80,320)],rec[320][1]))
    rng=np.random.default_rng(82)
    for d in (3,4,6):
        Q=np.linalg.qr(rng.normal(size=(d,d)))[0]
        for j in (0,1,d):
            val=np.linspace(.25,.88,d)
            val[:j]*=-1
            B=(Q*val)@Q.T
            # Only the clock changes when B is scaled to fit the pilot.
            _,G,_=flow(B)
            assert np.allclose(G[-1],limit(B),rtol=1e-7,atol=1e-8)
    print('Additional 3D, 4D and 6D definite and mixed-sign mean-flow checks passed.')

if __name__=='__main__': main()
