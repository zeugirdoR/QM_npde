"""Chronological and balanced cuts of the conditional history.

Run OPENBLAS_NUM_THREADS=1 python3 -B hm_rank.py > hm_rank.txt.
The first n=floor(m/2) bits form the left index x, the rest form z.
In each nonzero A sector the intermediate B state is psi=xi*phase times
a Walsh character. The latter only changes local signs. This calculation
describes a unit-norm conditional sector, not its weight in a trained law.

Full rank. Let N=2**n. Remove the nonzero products internal to each side
and normalize the cross-graph sign matrix H so H H^T = I. The identity
follows from full GF(2) row rank, since different x give distinct Walsh
characters on z. The one crossing Markov amplitude is b[x_last,z_first],
where b[p,:]=(cos(beta+p delta),sin(beta+p delta)). For positive b, divide
columns by b[0,z_first], obtaining X=P0 H + P1 H D. P0,P1 select the last
left bit, and D has diagonal b[1,z_first]/b[0,z_first]>0. X H^T has identity
upper block and a positive-definite lower diagonal block of H D H^T.
Thus X has rank N even when the smallest singular values fall below roundoff.
With no graph the amplitude is a scaled two-by-two bridge, of rank 1 or 2.

Returned kernel. For R[k,j]=(-1)^(k.j) sum_y (-1)^(k.y) psi[y] V2[y,j],
consider R/sqrt(2**m) grouping each (k_i,j_i) on one site. This is the
unweighted kernel before the exceptional reference-row correction. The final
sign is on-site, as is a normalized Walsh change of k. It therefore suffices
to study psi[y] V2[y,j]. The left product of V2 factors gives a normalized
left vector for each x, with different x orthogonal. Only the first right
factor depends on x_last. Summing j on the right multiplies the Gram cross
blocks by cos(eta) and leaves the diagonal blocks unchanged. Equivalently the
new Gram is a convex combination of the old Gram and a local sign conjugate.
It is still full rank with the graph and is no more concentrated. We compute
this spectrum by appending two columns per z with relative angle eta, not by
forming an exponentially larger kernel. We explicitly verify small cases.

Fixing a nonzero k_left retains the same normalized spectrum: after removing
the on-site signs and undoing the right Walsh, the left transform from x to
j_left is a diagonal Walsh sign times the orthogonal left inverse chain. Each
such submatrix has 1/N of the total squared norm. Altering the row k=0 cannot
affect any of them. Hence an arbitrary k=0 replacement leaves rank at least N
and absolute squared rank-chi error at least (1-1/N) times the table's error
on the original norm scale. Multiplying rows by learned weights or summing
to a final density is different and this argument gives no such guarantee.

Approximation bounds. Write p for the maximum transition probability. Either
x_last block is a diagonally scaled Walsh submatrix, with operator norm at
most sqrt(N)*p**(m/2). Thus any squared Schmidt value is <= 2*N*p**m.
When beta=pi/4, delta=.17, sqrt(2)*p<1 so fixed retained mass needs
exponentially many terms. For the flat state every squared value is 1/N.

Even for strongly biased fixed positive transitions there is a weaker
asymptotic bound. Select floor(n/2) left bits of one parity avoiding the last
left bit. Their cross rows are independent. One parity of the right columns
then gives rank r>=ceil(floor(n/2)/2). Keep an invertible r-by-r minor. Fix
all other bits, partitioning the original matrix into disjoint rectangular
blocks. No two free bits are adjacent. Within each normalized block the
probabilities factor as P(x)Q(z) over free bits and the sign is the minor's
graph sign up to row/column signs. Each conditional bit probability lies in
[a,1-a] for a>0 computed below. For two independent P draws let d be their
XOR. Purity of the normalized block is
    E_d product_{i:(C^T d)_i=1} (1-2 q_i)^2
where q_i are the free right-bit probabilities and C is the chosen minor.
This is <= E_d rho**weight(C^T d), rho=(1-2a)^2. Retain each output equation
with probability 1-rho. The expectation is the chance every retained output
is zero. For s equations the probability is <= (1-2a(1-a))**s by conditioning
on all independent d bits except s pivots. Averaging s gives the bound
    purity <= [1-8a^2(1-a)^2]^r = B.
A rank-chi approximation restricts to rank <=chi in every block. By Cauchy-
Schwarz the top chi weights in a normalized block sum to <=sqrt(chi*B).
Summing minimum squared errors over the disjoint blocks yields retained mass
<=sqrt(chi*B) for the whole matrix. The fitted-angle exponent is tiny.
These are chronological-cut bounds, not a general simulation lower bound.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import dynamic as dy
from hm_graph import edges, phase, rank2


def cuts(m):
    """Count all unordered balanced cuts, represented by the side with bit 0."""
    n = m//2
    assert m == 2*n
    rows = [0]*m
    for i,j in edges(m):
        rows[i] |= 1 << j
        rows[j] |= 1 << i
    assert rank2(rows[:n]) == n
    hist = [0]*(n+1)
    champion = None
    minimum = n+1
    for tail in itertools.combinations(range(1,m),n-1):
        left = (0,)+tail
        mask = sum(1 << k for k in left)
        rank = rank2(rows[i] & ~mask for i in left)
        hist[rank] += 1
        if rank < minimum:
            minimum, champion = rank, left
    assert sum(hist) == math.comb(m,n)//2
    print('m=%2d edges=%2d chronological_GF2=%2d min_balanced_GF2=%2d min_flat_rank=%4d' %
          (m,len(edges(m)),n,minimum,1 << minimum), 'one_side',champion,
          'rank:cuts', {j:count for j,count in enumerate(hist) if count})


def min_conditional(beta,delta):
    angles = np.array([beta,beta+delta])
    T = np.stack((np.cos(angles)**2,np.sin(angles)**2),axis=-1)
    interior = [T[i,j]*T[j,k]/(T@T)[i,k] for i,j,k in itertools.product(range(2),repeat=3)]
    return min(interior + [T.min()]), T.max()


def gram_spectrum(L, eta, flat=False):
    """Return squared singular values. The final matrix has N rows, not N^2."""
    n = len(L)
    if eta == 0:
        X = L
    else:
        X = np.zeros((n,L.shape[1]*2))
        X[:n//2,:L.shape[1]] = L[:n//2]
        X[n//2:,:L.shape[1]] = np.cos(eta)*L[n//2:]
        X[n//2:,L.shape[1]:] = np.sin(eta)*L[n//2:]
    # For the uniform graph check orthogonality directly, and still use
    # an independent SVD at small sizes. Avoid rounding-dependent cutoffs.
    if flat:
        np.testing.assert_allclose(n*X@X.T, np.eye(n), atol=5.e-13,rtol=0.)
        if n > 64:
            return np.ones(n)/n
    s = np.linalg.svd(X, compute_uv=False)
    assert abs(s@s-1.) < 2.e-12
    return (s*s)/(s@s)


def literal(psi, gamma, eta):
    """Dense kernel for small m to independently check paired-site spectra."""
    D = len(psi)
    m = D.bit_length()-1
    n = 1 << (m//2)
    y = np.arange(D)
    W = np.array([(-1.)**int(i).bit_count() for i in y])[y[:,None]&y]
    V = np.eye(D)
    for i in range(m):
        bit = 1 << i
        for k in range(D):
            if k & bit:
                continue
            angle = gamma + (eta if i and (k & (bit>>1)) else 0.)
            c,s = np.cos(angle),np.sin(angle)
            v,w = V[k],V[k+bit]
            v[:],w[:] = c*v-s*w,s*v+c*w
    R = W*((W*psi)@V)/np.sqrt(D)
    M = R.reshape(D//n,n,D//n,n).transpose(1,3,0,2).reshape(n*n,-1)
    full = np.linalg.svd(M,compute_uv=False)**2
    fixed = n*np.linalg.svd(M[n:2*n],compute_uv=False)**2
    np.testing.assert_allclose(full[:n],fixed,atol=1.e-12,rtol=0.)
    return full


def report(m, name, key, rank, weights):
    vals = np.maximum(weights,0.)
    reff = 1/(vals@vals)
    entropy_rank = np.exp(-np.sum(vals[vals>0]*np.log(vals[vals>0])))
    r999 = int(np.searchsorted(np.cumsum(vals),.999))+1
    discarded = [sum(vals[b:]) if b<rank else 0. for b in (2,4,8,16)]
    assert r999 <= rank and np.sum(vals[rank:]) < 1.e-24
    print('%2d %-8s %-10s %4d %4d %10.6g %10.6g %4d' %
          (m,name,key,rank,np.count_nonzero(vals>1.e-24),reff,entropy_rank,r999),
          ' '.join('%11.5g' % d for d in discarded))


def run():
    sizes = (4,8,12,16,20)
    settings = [('primary',.35,1.2),('flat',np.pi/4,0.),('broad',np.pi/4,.17)]
    _,_,_,gamma,eta = json.loads(Path('rc_policy.json').read_text())['net']
    print('Nonzero A sector and unweighted return kernel, no reference correction.')
    print('Common return angles gamma, eta =',gamma,eta)
    print('For a flat graph state a balanced cut of binary rank g has 2^g equal nonzero weights.')
    for m in sizes:
        cuts(m)
    print('Conditional lower probability a, purity exponent per minor bit, sqrt(2)*p')
    for key,b,d in settings:
        a,p = min_conditional(b,d)
        print(key, b,d, 'a=%.10g exponent=%.10g sqrt(2)*p=%.10g' %
              (a,-np.log1p(-8*a*a*(1-a)**2),math.sqrt(2.)*p))
    print('rank is algebraic, num counts singular values >1e-12, R2=inverse purity, R1=exp(entropy).')
    print('r999 retains 99.9% of mass. Err chi is the optimal discarded squared norm at this cut.')
    print('m  angles   stage      rank  num         R2         R1 r999       Err2        Err4        Err8       Err16')
    maxerr = 0.
    for m in sizes:
        n = 1 << (m//2)
        sign = phase(m)
        for key,b,d in settings:
            xi = dy.paths(m,b,d,m)[0]
            assert xi.min()>0.
            for memory in (False,True):
                psi = xi*sign if memory else xi
                L = psi.reshape(-1,n).T.copy()
                history = gram_spectrum(L,0.,memory and d==0.)
                paired = gram_spectrum(L,eta,memory and d==0.)
                if m<=8:
                    exact = literal(psi,gamma,eta)
                    diff = max(np.max(abs(exact[:n]-paired)),sum(exact[n:]))
                    maxerr = max(maxerr,diff)
                    assert diff < 1.e-12
                assert np.max(np.cumsum(paired)-np.cumsum(history)) < 5.e-13
                if memory:
                    a,p = min_conditional(b,d)
                    assert history[0] <= 2*n*p**m+1.e-12
                    if d==0.:
                        np.testing.assert_allclose(history,np.ones(n)/n,atol=1.e-13,rtol=0.)
                label = 'on' if memory else 'off'
                report(m,key,label+'-input',n if memory else (2 if d else 1),history)
                report(m,key,label+'-return',n if memory else 2,paired)
    print('Largest absolute spectral error vs explicit returned tensor for m=4,8: %.4g' % maxerr)
    print('Normalized spectrum of fixed k_left=1 submatrix matches the whole kernel for m=4,8.')


if __name__ == '__main__':
    run()
