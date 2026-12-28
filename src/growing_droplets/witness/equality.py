"""Fixed-order measured-output obstruction in a travelling-memory circuit.

The test is standalone. Only NumPy is required. Signal bit j has integer weight
2**j and the pair gate indices are 2*signal + memory. No outcomes are discarded.
"""
from math import sqrt, ceil
import numpy as np

IDENTITY = np.eye(4)
SOURCE = np.eye(4)
SOURCE[2:, 2:] = [[0., -1.], [1., 0.]]
SIGNED_SWAP = np.eye(4)[[0, 2, 1, 3]]
SIGNED_SWAP[3, 3] = -1.
DEST = SIGNED_SWAP @ np.kron(np.array([[1., 1.], [-1., 1.]])/sqrt(2.), np.eye(2))

def parameters(d, b):
    if d < 1 or b < 1 or d*b < 2:
        raise ValueError('Positive integers d,b and at least two bits required')
    m = d*b
    r = min(2*d, m//2)
    return m, r, 1 << r

def visits(d, b):
    """Visit order 0,1,...,m-1,m-2,...,0,1,... with no duplicated turns."""
    m, r, _ = parameters(d,b)
    w = m-1
    actions = {}
    for i in range(r):
        left, right = i, m-r+i
        source, dest = (left, right) if i%2 == 0 else (right, left)
        for j, gate in ((source, SOURCE), (dest, DEST)):
            t = i*w + (j if i%2 == 0 else w-j)
            assert t not in actions
            actions[t] = j, gate
    for t in range(2*d*w+1):
        j = w-abs(w-t%(2*w))
        site, u = actions.get(t, (j, IDENTITY))
        assert site == j
        yield j,u

def simulate(d,b):
    m, r, K = parameters(d,b)
    # The memory is the fastest-varying index.
    z = np.zeros(2 << m)
    z[::2] = 1/sqrt(1 << m)
    for j,G in visits(d,b):
        if G is IDENTITY:
            continue
        # Apply gate simultaneously on all other-bit environments.
        v = z.reshape(-1, 2, 1 << j, 2)
        v[...] = np.einsum('abcd,hckd->hakb', G.reshape(2,2,2,2), v)
    return z.reshape(-1,2)

def coarse(psi,r):
    """Sum out the unpaired bits and memory, grouping y on rows, x on columns."""
    K = 1 << r
    return (abs(psi)**2).reshape(K,-1,K,2).sum(axis=(1,3))

def probability_bound(Q):
    # Column normalization preserves rank, with zero columns left zero.
    masses = Q.sum(axis=0)
    P = np.divide(Q,masses[None,:],out=np.zeros_like(Q),where=masses[None,:]>0)
    return np.sqrt(np.diag(Q)).sum()**2, np.trace(P)

def check():
    for gate in (SOURCE, DEST):
        assert np.linalg.norm(gate.T@gate-IDENTITY)<1.e-14
        assert abs(np.linalg.det(gate)-1)<1.e-14
    worst = 0.
    print('d b m visits pairs middle_bond adjacent_bond max_coarse_probability_error')
    for d,b in ((2,1),(3,1),(2,2),(2,4),(3,3),(3,4),(4,3),(4,4),(6,2),(8,2)):
        m,r,K = parameters(d,b)
        psi = simulate(d,b)
        seq=list(visits(d,b))
        assert len(seq)==2*d*(m-1)+1
        assert sum(g is not IDENTITY for j,g in seq)==2*r
        assert np.max(abs(psi[:,1]))<1.e-13
        v = np.arange(1<<m)
        match = ((v & (K-1))==(v >> (m-r)))
        expected = match/sqrt(1 << (m-r))
        assert np.max(abs(psi[:,0]-expected))<1.e-13
        Q = coarse(psi,r)
        err = np.max(abs(Q-np.eye(K)/K)); worst=max(err,worst)
        assert err<1.e-13
        rows=1<<(m//2)
        singular=np.linalg.svd(psi[:,0].reshape(-1,rows),compute_uv=False)
        assert np.allclose(singular[:K],1/sqrt(K),rtol=0,atol=1.e-13)
        assert np.linalg.norm(singular[K:])<1.e-13
        # Reorder signal bits to place the partners adjacent and the extras last.
        order=[j for i in range(r) for j in (i,m-r+i)]+list(range(r,m-r))
        reordered=psi[:,0].reshape((2,)*m).transpose(tuple(m-1-j for j in order))
        max_rank=max(np.linalg.matrix_rank(reordered.reshape(1<<k,-1),tol=1.e-12)
                     for k in range(1,m))
        assert max_rank==2
        print(d,b,m,len(seq),r,K,max_rank,'%.3g'%err)
    print('Worst measured probability error',worst)
    rng=np.random.default_rng(12320)
    tests=0
    for K in (2,4,8,16):
        for chi in (1,2,3,4,8):
            if chi>K:continue
            for _ in range(10):
                cplx=lambda n,m:rng.normal(size=(n,m))+1j*rng.normal(size=(n,m))
                A=cplx(K*2,chi)@cplx(chi,K*3)
                A/=np.linalg.norm(A)
                Q=(abs(A.reshape(K,2,K,3))**2).sum(axis=(1,3))
                affinity=np.sqrt(np.diag(Q)).sum()/sqrt(K)
                assert affinity<=sqrt(chi/K)+1.e-12
                Q=rng.random((K,chi))@rng.random((chi,K))
                Q/=Q.sum()
                score,trace=probability_bound(Q)
                assert score<=trace+1.e-12 and trace<=chi+1.e-12
                tests+=1
            Q=np.diag(np.arange(K)<chi)/chi
            score,trace=probability_bound(Q)
            assert abs(score-chi)<1.e-12 and abs(trace-chi)<1.e-12
    print('Random Born and direct probability rank tests each',tests)
    print('Analytic b=4, H <= 0.05, TV <= 0.05. Large rows use formulas only.')
    print('d m K lower_bond_H lower_bond_TV')
    for d in (2,4,6,8,10,12,16):
        m,r,K=parameters(d,4)
        print(d,m,K,ceil(K*(1-.05**2)**2),ceil(K*(1-.05)**2))

if __name__=='__main__':check()
