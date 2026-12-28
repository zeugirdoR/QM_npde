"""Audit the alternative DENSE decoder of tp_gates._collapse.

Run from this folder with OPENBLAS_NUM_THREADS=1 python3 -B dy_dense.py.
This decoder rotates every lower-bit spectator. It differs from the sparse
weighted Haar frame in dynamic.py. No fit, tuning, or hardware speed comparison
is made here. The simulator is valid for arbitrary real path amplitudes xi
supported on the low L bits, including amplitudes with signs and zeros.

Algorithm (little-endian bits, D=2^m)
--------------------------------------
Write F for the loader inverse with Fr=e0. After exchange and basis change the
state is |0,a> + |w,0>, w[0]=0. Controlled growth sends the second branch to
amplitudes w[k] xi[j] (-1)^(k dot j). Let H be the unnormalized Walsh matrix.
After undoing F on A, the sum of squared branch amplitudes is

 Q[x] = sum_kl F[k,x] w[k] F[l,x] w[l] f[k xor l],  f=H(xi^2).

The pinched law adds ||a||^2 r[x]^2 to Q. The coherent law adds a further
2 r[x] (F^T (w * H(a * xi)))[x]. The Walsh factors need only low L bits.

The fixed-column factorization F[k,x] = product_i R_i(x_{>i})[k_i,x_i]
holds because in the forward pass each rotation depends exclusively on
still-unmodified higher input bits. Undo spectators i>=L on w first. For
each resulting high output prefix, denote the 2^L entries by z. Form
 P(t) = sum_k z[k] product_i t_i^k_i.
In the ordinary polynomial square P(t)^2, each exponent alpha_i is 0,1,2.
The coefficient of t^alpha sums z[k]z[l] over k_i+l_i=alpha_i. Thus both
the Walsh factor f[alpha mod 2] and the pair of F entries are constant
within the group. Squaring via an FFT with length 3 along each axis is
alias-free. Contract grouped coefficients from high bit to low, branching
on x_i, by (R[0,x_i]^2, R[0,x_i]R[1,x_i], R[1,x_i]^2). Mixed terms already
include both orders. The product needs no extra factor of two.

Per prefix the FFT costs O(L 3^L), and the subsequent contraction costs
O(sum_i 2^i 3^(L-i)) = O(3^L). Streaming the prefixes gives total readout
time O(m D + (L+1) D (3/2)^L), storage O(D+3^L), excluding seed preparation.
At full depth this is O(m 3^m) time, subquadratic in D but exponential in m.
The reference path summation below is used for auditing only.
"""
import json
import numpy as np
from roots import fwht


def rotations(r):
    """List R_i[prefix, output bit, input bit] in the forward F direction."""
    u = r.copy()
    stages = []
    n = 1
    while n < len(u):
        a, b = u[::2*n], u[n::2*n]
        angle = np.arctan2(b, a)
        c, s = np.cos(angle), np.sin(angle)
        stages.append(np.array([[c, s], [-s, c]]).transpose(2, 0, 1))
        a[:] = np.hypot(a, b)
        n *= 2
    return stages


def transform(stages, x, inverse=False, lo=0):
    """F or F^T on the last axis. Optionally rotate just the high bits."""
    y = x.copy()
    order = range(lo, len(stages))
    for i in reversed(order) if inverse else order:
        G = stages[i]
        if inverse:
            G = G.transpose(0, 2, 1)
        block = y.reshape(-1, len(G), 2, 1 << i)
        block[:] = np.einsum('pab,npbk->npak', G, block)
    return y


def quadratic(stages, w, xi):
    L = len(xi).bit_length()-1
    if L == 0:
        return (transform(stages, w, True)*xi[0])**2
    idx = np.zeros(1, dtype=int)
    for i in range(L):
        idx = np.concatenate([idx, idx+(1 << i), idx])
    factor = fwht(xi*xi)[idx]
    z = transform(stages, w, True, lo=L).reshape(-1, 1 << L)
    result = np.empty_like(z)
    for prefix, row in enumerate(z):
        spec = np.fft.fftn(row.reshape((2,)*L), s=(3,)*L, axes=tuple(range(L)))
        C = factor*np.fft.ifftn(spec*spec).real.ravel()
        # Leading dimensions index the output bits already chosen, in MSB order.
        for i in reversed(range(L)):
            count = 1 << (L-1-i)
            R = stages[i][prefix*count:(prefix+1)*count]
            a, b = R[:, 0, :], R[:, 1, :]
            mix = np.stack([a*a, a*b, b*b], axis=2)
            C = np.einsum('pxa,pak->pxk', mix, C.reshape(count, 3, -1))
        result[prefix] = C.ravel()
    return result.ravel()


def marginal(r, v, s, xi):
    """Return the unconditional coherent and pinched marginal, without clipping."""
    D, p = len(r), len(xi)
    assert D >= p >= 1 and D & (D-1) == p & (p-1) == 0
    stages = rotations(r)
    a, w = transform(stages, np.stack((v, s)))
    assert abs(w[0]) < 1.e-12
    w[0] = 0.
    Q = quadratic(stages, w, xi)
    response = transform(stages, w*np.tile(fwht(a[:p]*xi), D//p), True)
    base = (a @ a)*r*r + Q
    return base + 2.*r*response, base


def paths(L, beta, delta):
    """Full Markov path products with previous output bit zero at i=0."""
    j = np.arange(1 << L)
    xi = np.ones(len(j))
    prev = 0
    for i in range(L):
        bit = (j >> i) & 1
        angle = beta + delta*prev
        xi *= np.where(bit, np.sin(angle), np.cos(angle))
        prev = bit
    return xi


def direct_matrix(r, v, s, beta, delta, L):
    """Small independent check. Apply each controlled rotation to a joint array."""
    import tp_gates
    D = len(r)
    F = np.eye(D)
    for col in F.T:
        tp_gates._collapse(r, companion=col)
    assert np.max(abs(F @ r-np.eye(D)[0])) < 1.e-12
    M = np.zeros((D, D))
    M[:, 0] = F @ s
    M[0] = F @ v
    for i in range(L):
        j = np.arange(D)
        j = j[(j & (1 << i)) == 0]
        prev = (j >> (i-1)) & 1 if i else np.zeros(len(j))
        sign = 1.-2.*((np.arange(1, D) >> i) & 1)
        angle = sign[:, None]*(beta + delta*prev)
        c, t = np.cos(angle), np.sin(angle)
        k = j+(1 << i)
        a, b = M[1:, j], M[1:, k]
        M[1:, j], M[1:, k] = c*a-t*b, t*a+c*b
    ref = np.outer(r, M[0])
    M[0] = 0.
    rest = F.T @ M
    return ((ref+rest)**2).sum(1), (ref*ref+rest*rest).sum(1)


def direct_blocks(r, v, s, xi, size=64):
    """Explicitly sum all B outcomes in blocks, no polynomial or Walsh transform."""
    import tp_gates
    D = len(r)
    a, w = v.copy(), s.copy()
    tp_gates._collapse(r, companion=a)
    tp_gates._collapse(r, companion=w)
    assert abs(w[0]) < 1.e-12
    w[0] = 0.
    parity = np.array([(-1.)**k.bit_count() for k in range(D)])
    stages = rotations(r)
    q, qd = np.zeros(D), np.zeros(D)
    for start in range(0, D, size):
        ids = np.arange(start, min(start+size, D))
        signs = parity[ids[:, None] & np.arange(D)]
        branch = transform(stages, signs*w, True)*xi[ids, None]
        ref = a[ids, None]*r
        q += ((ref+branch)**2).sum(0)
        qd += (ref*ref+branch*branch).sum(0)
    return q, qd


def checks():
    rng = np.random.default_rng(314159)
    worst = np.zeros(2)
    cases = 0
    for m in range(1, 8):
        D = 1 << m
        for zeros in (False, True):
            r = rng.uniform(.05, 1., D)
            if zeros:
                r[:max(1, D//4)] = 0.
            r /= np.linalg.norm(r)
            v, s = rng.normal(size=(2, D))
            s -= r*(s @ r)
            norm = np.sqrt(v @ v+s @ s)
            v, s = v/norm, s/norm
            for L in range(m+1):
                for beta, delta in ((.35, 1.2), (-.71, 1.92)):
                    xi = paths(L, beta, delta)
                    q = np.array(marginal(r, v, s, xi))
                    ref = np.array(direct_matrix(r, v, s, beta, delta, L))
                    worst = np.maximum(worst, np.max(abs(q-ref), axis=1))
                    assert min(q.min(), ref.min()) >= -1.e-12
                    assert np.max(abs(q.sum(1)-1.)) < 1.e-12
                    cases += 1
    assert max(worst) < 1.e-12
    print('Alternative dense loader, not the sparse Haar estimator. No postselection.')
    print('Seed 314159. Direct joint Ry vs ternary contraction, m=1..7, all L=0..m.')
    print('Random roots with/without zeros, positive and signed path amplitudes.')
    print(f'{cases} small cases. Maximum abs errors coherent={worst[0]:.6e} pinched={worst[1]:.6e}')


def development_case():
    import signed
    import twopop as tp
    with open('development.json') as file:
        row = next(item for item in json.load(file)
                   if item['case'] == 'chain' and item['n'] == 65536 and item['seed'] == 796427389)
    unit = signed.data(row)[-1][0]
    axis = tp.axis(unit, .93)
    r = axis.r
    z, V, S, *_ = tp.run(axis, tp.target(unit, 0), [.01, 1.55, 0., 4], True)
    v, s = V[0]+z[0]*r, S[0]
    L = len(r).bit_length()-1
    xi = paths(L, .35, 1.2)
    q, qd = marginal(r, v, s, xi)
    ref, ref_d = direct_blocks(r, v, s, xi)
    err = max(abs(q-ref))
    err_d = max(abs(qd-ref_d))
    assert max(err, err_d, abs(q.sum()-1.), abs(qd.sum()-1.)) < 1.e-12
    assert min(q.min(), qd.min()) >= -1.e-12
    h = r @ v
    vac = qd+2.*h*xi[0]*r*s
    simple = (h*r+xi[0]*s)**2+(1.-h*h-xi[0]**2*(s @ s))*r*r
    mass = s @ s
    bound = np.sqrt(mass*max(0., (v @ v)-h*h)*max(0., 1.-xi[0]**2))
    gap = .5*np.sum(abs(q-vac))
    cheap = .5*np.sum(abs(q-simple))
    assert gap <= bound+1.e-12 and cheap <= bound+(1.-xi[0]**2)*mass+1.e-12
    print('Development illustration only. First split of', row)
    print('x=.93 empirical target, ridge=.01 exchange time=1.55 sweeps=4 beta=.35 delta=1.2')
    print(f'D={len(r)} L={L} ternary coefficients={3**L} full joint entries={len(r)**2}')
    print(f'All paths, block size 64. Maximum abs errors coherent={err:.6e} pinched={err_d:.6e}')
    print(f'Coherent mass={q.sum():.16g} pinched mass={qd.sum():.16g} minimum cell={min(q.min(),qd.min()):.6e}')
    print(f'TV vs pinched={.5*np.sum(abs(q-qd)):.6e}. TV vs vacuum-only interference={gap:.6e} bound={bound:.6e}')
    print(f'TV vs simple residual replacement={cheap:.6e} bound={bound+(1.-xi[0]**2)*mass:.6e}')


if __name__ == '__main__':
    checks()
    development_case()
