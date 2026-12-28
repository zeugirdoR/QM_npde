"""Pointwise Hessian-adapted quantum Droplet. Classical numerical reference.
Requires NumPy only. The metric G acts on squared distances, with det(G)=1.
The separate row-preparation registers represent an ideal quantum model.
This file does not prepare physical states or implement a resource speedup.
"""
from math import gamma, pi
import numpy as np

def constant(d):
    return gamma(d/2+3)/(2*pi**(d/2))

def rows(X,z,radius):
    X=np.asarray(X,float)
    z=np.asarray(z,float)
    if X.ndim!=2 or min(X.shape)<1 or z.shape!=(X.shape[1],):
        raise ValueError('Supply an n by d array and a d-vector')
    if not (np.isfinite(X).all() and np.isfinite(z).all()
            and np.isfinite(radius) and radius>0):
        raise ValueError('Nonfinite values or nonpositive radius')
    return (X-z)/radius

def pilot_state(X,z,b):
    """Normalized row amplitudes [slack amplitude, d coordinates, outside].
    They form the full joint pure state after dividing by sqrt(n).
    """
    U=rows(X,z,b)
    s=1-(U*U).sum(axis=1)
    active=s>0
    return np.column_stack([np.sqrt(np.maximum(0,s)),U*active[:,None],~active])

def hessian(X,z,b,*,shots=None,seed=None):
    """Infer the Hessian of a biweight pilot from register probabilities.
    shots is the number per basis, one computational and d(d-1)/2 rotated.
    With shots=None the result is the analytic pilot, up to round-off.
    """
    V=pilot_state(X,z,b)
    n,q=V.shape
    d=q-2
    rho=V.T@V/n
    T=rho[1:-1,1:-1].copy()
    s=rho[0,0]
    if shots is not None:
        if not isinstance(shots,(int,np.integer)) or shots<1:
            raise ValueError('shots must be a positive integer per basis')
        rng=np.random.default_rng(seed)
        freq=rng.multinomial(shots,np.diag(rho).clip(min=0)/rho.trace())/shots
        np.fill_diagonal(T,freq[1:-1])
        s=freq[0]
        for j in range(d):
            for k in range(j):
                mid=(rho[j+1,j+1]+rho[k+1,k+1])/2
                off=rho[j+1,k+1]
                p=np.maximum([mid+off,mid-off,1-2*mid],0.)
                plus,minus,_=rng.multinomial(shots,p/p.sum())
                T[j,k]=T[k,j]=(plus-minus)/(2*shots)
    return (4*constant(d)/b**(d+2))*(2*T-s*np.eye(d))

def metric(H,*,cap=25.,saddle='squeeze',tol=1.e-12):
    """Return a positive, unit-determinant precision matrix.
    cap=None removes the spectral bound. 'squeeze' minimizes condition
    number among cancelling shapes. 'paper' applies Rodriguez eq. (68).
    Singular semidefinite or effectively zero matrices use a sphere.
    """
    H=np.asarray(H,float)
    if (H.ndim!=2 or len(H)==0 or H.shape[0]!=H.shape[1]
        or not np.allclose(H,H.T) or not np.isfinite(H).all()):
        raise ValueError("Expected a finite symmetric Hessian")
    if cap is not None and (not np.isfinite(cap) or cap<1):
        raise ValueError('cap must be at least 1 or None')
    if saddle not in ('squeeze','paper') or not (0<=tol<1):
        raise ValueError('Unknown saddle rule or invalid tolerance')
    val,U=np.linalg.eigh((H+H.T)/2)
    scale=np.max(abs(val))
    if scale==0: return np.eye(len(H))
    v=val/scale
    pos=v>tol
    neg=v< -tol
    if pos.all() or neg.all():
        g=abs(v)
    elif pos.any() and neg.any():
        P=v[pos].sum()
        N=-v[neg].sum()
        if saddle=='paper' and np.all(pos|neg):
            g=abs(v)/np.where(pos,neg.sum(),pos.sum())
        else:
            g=np.where(pos,P,np.where(neg,N,np.sqrt(P*N)))
    else:
        return np.eye(len(H))
    if cap is not None:
        g=np.maximum(g,g.max()/cap)
    g=np.exp(np.log(g)-np.log(g).mean())
    return (U*g)@U.T

def density(X,z,h,G=None,*,shots=None,seed=None):
    """Fixed-query estimate, including det(G) if G is not unit determinant."""
    U=rows(X,z,h)
    d=U.shape[1]
    G=np.eye(d) if G is None else np.asarray(G,float)
    if G.shape!=(d,d) or not np.isfinite(G).all() or not np.allclose(G,G.T):
        raise ValueError('Invalid metric')
    V=U@np.linalg.cholesky(G)
    slack=np.maximum(0.,1-(V*V).sum(axis=1))
    a=np.mean(slack**2)
    if shots is not None:
        if not isinstance(shots,(int,np.integer)) or shots<1:
            raise ValueError('shots must be a positive integer')
        a=np.random.default_rng(seed).binomial(shots,a)/shots
    return constant(d)*np.sqrt(np.linalg.det(G))*a/h**d

def adaptive(Xpilot,Xeval,z,b,h,*,cap=25.,pilot_shots=None,readout_shots=None,seed=0):
    """Keep the pilot independent of the final average for the local analysis."""
    rng=np.random.default_rng(seed)
    H=hessian(Xpilot,z,b,shots=pilot_shots,seed=rng)
    G=metric(H,cap=cap)
    return density(Xeval,z,h,G,shots=readout_shots,seed=rng),G,H

def check():
    rng=np.random.default_rng(20261222)
    for d in (2,3,4,6):
        X=rng.normal(size=(270,d))
        z=rng.normal(size=d)*.25
        b=2.2
        V=pilot_state(X,z,b)
        assert np.allclose((V**2).sum(axis=1),1)
        U=(X-z)/b
        s=1-(U**2).sum(axis=1)
        T=U[s>0].T@U[s>0]/len(X)
        direct=4*constant(d)/b**(d+2)*(2*T-np.maximum(s,0).mean()*np.eye(d))
        assert np.allclose(hessian(X,z,b),direct,atol=1e-13)
        # Hessian from central differences away from all support boundaries.
        step=min(1.e-4,b*np.min(abs(np.linalg.norm(U,axis=1)-1))/5)
        D=np.eye(d)*step
        fd=np.array([[(density(X,z+u+v,b)-density(X,z+u-v,b)-
                       density(X,z-u+v,b)+density(X,z-u-v,b))/(4*step**2)
                     for u in D] for v in D])
        assert np.allclose(fd,direct,atol=1e-7)
        for j in range(d):
            for k in range(j):
                diff=np.mean(((V[:,j+1]+V[:,k+1])/np.sqrt(2))**2-
                             ((V[:,j+1]-V[:,k+1])/np.sqrt(2))**2)
                assert np.isclose(diff,2*T[j,k])
        # Recompute two conditional registers from row i and measure both 0.
        H=hessian(X,z,b)
        G=metric(H)
        V2=pilot_state((X-z)@np.linalg.cholesky(G),np.zeros(d),b)
        assert np.isclose(constant(d)*np.mean(V2[:,0]**4)/b**d,density(X,z,b,G))
        R=np.linalg.qr(rng.normal(size=(d,d)))[0]
        for npos in range(d+1):
            lamb=np.arange(1.,d+1)
            lamb[npos:]*=-1
            H=(R*lamb)@R.T
            for method in ('squeeze','paper'):
                G=metric(H,cap=None,saddle=method)
                assert np.isclose(np.linalg.det(G),1) and np.linalg.eigvalsh(G).min()>0
                tr=np.trace(np.linalg.solve(G,H))
                if 0<npos<d:
                    assert abs(tr)<1e-10
                    ratio=sum(lamb[:npos])/abs(sum(lamb[npos:]))
                    if method=='squeeze':
                        assert np.isclose(np.linalg.cond(G),max(ratio,1/ratio))
                else:
                    assert np.isclose(abs(tr),d*np.prod(abs(lamb))**(1/d))
    # A simple nonasymptotic identity in the 1992 paper for the Droplet.
    for d in (2,3,4,6):
        t=(4*(d+1)/(d*(d+6)))**(d/2)
        moment=t**(2/d)*d/(d+1)
        assert np.isclose(1/(d+6)-(1-moment)/(d+2),0)
    assert np.allclose(metric(np.diag([0.,2.])),np.eye(2))
    H=np.diag([3.,2.,0.,-1.])
    assert np.isclose(np.trace(np.linalg.solve(metric(H,cap=None),H)),0)
    print('Amplitude, Hessian, finite differences, determinant, signed-curvature and moment checks passed.')
    print('At a 2D peak with a 16:1 curvature ratio, G =')
    print(metric(np.diag([-16.,-1.])))
    print('Optimized leading MSE / sphere = %.6f'%((8/17)**(2/3)))

if __name__=='__main__': check()
