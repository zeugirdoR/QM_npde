"""Exchangeable binary split, ideal scalar readout. Run with python3 order.py.

For fixed final n, rho[t,c] is the average Dicke density matrix conditional
on c ones among t observations. The last observation is one with probability
c/t, independently of the unknown Bernoulli parameter after conditioning.
Even when the two updates fail to commute, the mixture recurrence evaluates
the order-averaged response using polynomial memory and time. The exponential
enumeration below is only a small-n independent check and risk calculation.
"""
from math import comb
import numpy as np
from scipy.linalg import expm


def gates(n, K, w=1., a=1., kappa=1.):
    """Dicke index j counts ones. Ry rotation comes before the pair phases."""
    if n < 1 or K < 2 or w < 0:
        raise ValueError('Require n >= 1, K >= 2 and w >= 0.')
    j = np.arange(K+1)
    h = np.sqrt((K-j[:-1])*(j[:-1]+1))/2
    generator = np.diag(h, -1) - np.diag(h, 1)
    pair = ((K-2*j)**2-K)/2
    phase = np.exp(-1j*kappa*pair/((K-1)*(n+w)))
    U = [phase[:, None]*expm((1-2*z)*a/(n+w)*generator) for z in (0, 1)]
    init = np.sqrt([comb(K, k)/2**K for k in j])
    return U, init, 1.-j/K  # probability of zero, (1+<Z_0>)/2


def average(n, K, w=1., a=1., kappa=1.):
    """One response per count c=0,...,n by exact conditional mixing."""
    U, x, weights = gates(n, K, w, a, kappa)
    rho = np.outer(x, x).astype(complex)[None]
    for t in range(1, n+1):
        mixed = np.zeros((t+1, K+1, K+1), complex)
        for z, u in enumerate(U):
            mass = (np.arange(1, t+1) if z else np.arange(t, 0, -1))/t
            mixed[z:z+t] += (u @ rho @ u.conj().T) * mass[:, None, None]
        rho = mixed
    diag = np.diagonal(rho, axis1=1, axis2=2).real
    assert np.max(abs(diag.sum(axis=1)-1)) < 5e-11
    return np.clip(diag @ weights, 0, 1)


def enumerate_orders(n, K, w=1., a=1., kappa=1.):
    """Rows indexed by binary words in their chronological, MSB-first order."""
    if n > 18:
        raise ValueError('Use average() for n > 18.')
    U, x, weights = gates(n, K, w, a, kappa)
    states, counts = x[None], np.array([0])
    for _ in range(n):
        states = np.stack([states @ u.T for u in U], axis=1).reshape(-1, K+1)
        counts = np.stack((counts, counts+1), axis=1).ravel()
    assert np.max(abs((abs(states)**2).sum(axis=1)-1)) < 1e-11
    return counts, np.clip(abs(states)**2 @ weights, 0, 1)


def h2(p, q):
    """Squared Hellinger distance on the two outcomes, ranging from 0 to 1."""
    return .5*((np.sqrt(p)-np.sqrt(q))**2 + (np.sqrt(1-p)-np.sqrt(1-q))**2)


def main():
    print('One Bernoulli split. Exact enumeration. a = kappa = w = 1.')
    print(' K  n  true p     ordered H2      averaged H2      count H2         H2 saved')
    errors, gaps = [], []
    for K, n in ((2, 6), (4, 10), (8, 16)):
        c, q = enumerate_orders(n, K)
        avg = average(n, K)
        j = np.arange(n+1)
        mult = np.bincount(c)
        assert np.array_equal(mult, [comb(n, i) for i in j])
        errors.append(np.max(abs(np.bincount(c, q)/mult-avg)))
        for p in (.02, .1, .3, .5, .7, .9, .98):
            # Weight each order by its exact probability. Group only after
            # evaluating its nonlinear loss. This is not H2 of the mean law.
            mass = mult * p**j * (1-p)**(n-j)
            assert abs(mass.sum()-1) < 1e-12
            conditional = np.bincount(c, h2(p, q))/mult
            smoothed = (j+.5)/(n+1)
            gap = conditional-h2(p, avg)
            assert gap.min() > -1e-12
            risks = mass @ np.column_stack([conditional, h2(p, avg), h2(p, smoothed), gap])
            gaps.append(risks[3])
            print(f'{K:2d} {n:2d}  {p:5.2f}', *(f'{v:16.10f}' for v in risks))
        ids = np.flatnonzero(c == n//2)
        lo, hi = ids[q[ids].argmin()], ids[q[ids].argmax()]
        print('Same count', n//2, 'min', format(lo, f'0{n}b'), f'{q[lo]:.10f}',
              'max', format(hi, f'0{n}b'), f'{q[hi]:.10f}', 'average', f'{avg[n//2]:.10f}')
        # Turning off pair phases gives a commuting family with no order effect.
        c0, q0 = enumerate_orders(n, K, kappa=0.)
        closed = (1+np.sin((2*c0-n)/(n+1)))/2
        assert np.max(abs(q0-closed)) < 1e-11
    assert max(errors) < 1e-11 and min(gaps) > 0
    print('Max conditional mean discrepancy', f'{max(errors):.3e}')
    print('Strict H2 risk reductions', sum(g > 0 for g in gaps), 'of', len(gaps))
    print('Commuting control matched the closed form for every tested order.')


if __name__ == '__main__':
    main()
