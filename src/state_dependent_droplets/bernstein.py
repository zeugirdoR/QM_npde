"""Dynamic Hellinger score via coherent count controls. Run with one BLAS thread.

This is a small real-valued density-matrix benchmark. Only the simulator sums
over unmeasured references. The physical circuit has no probability oracle.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.special import gammaln, xlogy
from scipy.integrate import solve_ivp
from scipy.stats import binom

D = 4                     # Z_2 x Z_2. Addresses 0,1,2,3.
L = D*D                   # A single decoded pair |x,z>.
EPS = 1.e-6
p = np.array([.42, .12, .29, .17])
s = np.sqrt(p)
b = np.sqrt([.24, .30, .14, .32])
e0 = np.eye(D)[0]
u = s + e0
J = np.eye(D) - 2*np.outer(u,u)/(u@u)
labels = np.arange(L)//D
j = np.arange(L)%D
R = np.eye(L)[(labels ^ j)*D+j] @ np.kron(np.eye(D),J)
psi = R @ np.kron(s,s)
rho0 = np.outer(psi,psi)
assert np.allclose(psi, -np.kron(s,e0))

def shift(h):
    a = np.eye(D)[np.arange(D)^h]
    return R @ np.kron(a,a) @ R.T
# Positive and negative translates coincide on a binary grid.
branches = [(np.eye(L), .5, 1.), (shift(1), .25, -1.), (shift(2), .25, -1.)]

def cells(rho):
    return np.diag(rho).reshape(D,D).sum(1)

def H(a,b):
    return np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2.)

def score_values(m):
    """Twice the forward difference, times degree and known target root."""
    n = m+1
    f = np.sqrt((1.-EPS)*np.arange(n+1)/n + EPS/D)
    return (2*(1.-EPS)/(f[1:]+f[:-1]))[:,None]*b

def score(q,m):
    if m is None:
        return (1.-EPS)*b/np.sqrt((1.-EPS)*q+EPS/D)
    return (binom.pmf(np.arange(m+1)[:,None],m,q)*score_values(m)).sum(0)

def generator(rho,m):
    d = score(cells(rho),m)[labels]
    X = (d[:,None]-d)*rho
    return sum(2*w*sign*(C@X@C.T) for C,w,sign in branches)

def derivative(rho,m):
    K = generator(rho,m)
    return K@rho-rho@K

def reference(time,m=None):
    # Classical ideal flow. No claim that this numerical solver is a circuit.
    out = solve_ivp(lambda t,v: derivative(v.reshape(L,L),m).ravel(),
                    [0,time],rho0.ravel(),method='DOP853',rtol=2.e-12,atol=2.e-14)
    assert out.success
    return out.y[:,-1].reshape(L,L)

@lru_cache(None)
def controls(m):
    bars = np.array(list(combinations(range(m+D-1),D-1)))
    counts = np.diff(np.column_stack((np.full(len(bars),-1),bars,
                                      np.full(len(bars),m+D-1))),axis=1)-1
    d = score_values(m)[counts,np.arange(D)]
    return counts,gammaln(m+1)-gammaln(counts+1).sum(1),d

def check_density(out):
    assert abs(np.trace(out)-1)<1.e-10 and np.max(abs(out-out.T))<1.e-11
    assert np.linalg.eigvalsh(out).min()>-1.e-10

def collision(rho,m,eta):
    """Exact reduced circuit. Contract the count and second-pair controls."""
    counts,logc,d = controls(m)
    weights = np.exp(logc+xlogy(counts,cells(rho)).sum(1))
    assert abs(weights.sum()-1)<1.e-10
    angle = 2*eta*(d[:,:,None]-d[:,None,:])
    co,si = np.cos(angle),np.sin(angle)
    out = np.zeros_like(rho)
    for C,w,sign in branches:
        a = C.T @ rho @ C
        part = np.zeros_like(a)
        for y in range(D):
            cy,sy = co[:,:,y],si[:,:,y]
            cc = (cy.T*weights)@cy
            ss = (sy.T*weights)@sy
            cs = sign*(cy.T*weights)@sy
            block = slice(y*D,(y+1)*D)
            part += (cc[labels[:,None],labels]*(a*cells(rho)[y])+
                     ss[labels[:,None],labels]*(rho*cells(a)[y])+
                     cs[labels[:,None],labels]*(a[:,block]@rho[block,:])+
                     cs.T[labels[:,None],labels]*(rho[:,block]@a[block,:]))
        out += w*(C@part@C.T)
    check_density(out)
    # Remove floating point trace drift before taking the next tensor power.
    return (out+out.T)/(2*np.trace(out))

def pure_one():
    """Independent pure circuit for m=1. Keep all selector and copy branches."""
    V = np.zeros((L,3,L,L))
    for h,(C,wt,sign) in enumerate(branches):
        A = np.outer(C.T@psi,psi)
        for c in range(L):
            ds = score_values(1)[(np.arange(D)==labels[c]).astype(int),np.arange(D)][labels]
            theta = 2*.1*sign*(ds[:,None]-ds)
            # V indices are output pair, retained selector, count pair, partner.
            V[:,h,c,:] = np.sqrt(wt)*psi[c]*(C@(np.cos(theta)*A+np.sin(theta)*A.T))
    v = V.reshape(L,-1)
    assert abs(np.linalg.norm(v)-1)<1.e-12
    return v@v.T

def independent_mixed(rho):
    """Direct 256-by-256 two-pair unitaries for second m=1 round."""
    out = np.zeros_like(rho)
    swap = np.eye(L*L).reshape(L,L,L,L).transpose(1,0,2,3).reshape(L*L,L*L)
    for C,wt,sign in branches:
        start = np.kron(C.T@rho@C,rho)
        for c in range(D):
            ds = score_values(1)[(np.arange(D)==c).astype(int),np.arange(D)][labels]
            theta = (2*.1*sign*(ds[:,None]-ds)).ravel()
            U = np.diag(np.cos(theta))+np.sin(theta)[:,None]*swap
            assert np.max(abs(U@U.T-np.eye(L*L)))<1.e-12
            out += wt*cells(rho)[c]*(C@np.einsum('ijkj->ik',(U@start@U.T).reshape(L,L,L,L))@C.T)
    check_density(out)
    return out

def verify():
    # Walsh transform on each pair address. Independent total-momentum mask.
    G = np.array([[i&1,i>>1] for i in range(D)])
    F = (-1.)**(G@G.T)/np.sqrt(D)
    U = np.kron(F,F)@R.T
    P = G[labels^j]
    W = 1-((-1.)**(P[:,None,:]-P[None,:,:])).mean(-1)
    rng = np.random.default_rng(3119)
    A = rng.normal(size=(L,6))
    rho = A@A.T/np.sum(A*A)
    for m in (None,1,7):
        d = score(cells(rho),m)[labels]
        X = (d[:,None]-d)*rho
        check = U.T@((U@X@U.T)*W)@U
        assert np.max(abs(check-generator(rho,m)))<1.e-13
        assert np.trace(X.T@check)>0
    r1 = collision(rho0,1,.1)
    e1 = np.max(abs(pure_one()-r1))
    e2 = np.max(abs(independent_mixed(r1)-collision(r1,1,.1)))
    assert max(e1,e2)<1.e-12
    err = []
    for m in (0,1,3,7,15):
        h = 2.e-6
        diff = (collision(rho,m,h)-collision(rho,m,-h))/(2*h)
        err.append(np.linalg.norm(diff-derivative(rho,m)))
    assert max(err)<1.e-8
    print('Independent translated contractions agree with the spectral mask.')
    print('First pure, second mixed direct gate checks, maximum errors',e1,e2)
    print('Maximum finite-difference derivative error, Frobenius norm',max(err))

def main():
    verify()
    T = .2
    target = b*b
    ref = cells(reference(T))
    print('Starting q',p,'target',target,'H',H(p,target))
    print('Exact masked gradient at time',T,'q',ref,'target H',H(ref,target))
    print('count copies, relative initial derivative error, max score error')
    true = derivative(rho0,None)
    for m in (0,1,3,7,15,31,63,127,255,511,1023,4095):
        e = np.linalg.norm(derivative(rho0,m)-true)/np.linalg.norm(true)
        print(m, '%.9g %.9g'%(e,np.max(abs(score(p,m)-score(p,None)))))
    assert e<.001
    print('m rounds leaves  H_vs_target H_vs_exact_flow H_vs_poly_flow purity')
    for m in (0,1,3,7,15,31,63):
        poly = cells(reference(T,m))
        for rounds in (2,4,8,16) if m<=15 else (2,4):
            rho = rho0
            for _ in range(rounds):
                rho = collision(rho,m,T/rounds)
            q = cells(rho)
            print(m,rounds,(m+2)**rounds,'%.9g %.9g %.9g %.9g'%
                  (H(q,target),H(q,ref),H(q,poly),np.trace(rho@rho)))
if __name__=='__main__':
    main()
