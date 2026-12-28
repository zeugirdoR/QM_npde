"""Depth, Schmidt rank, probability outside the starting span and marginal tests.

From this folder run OPENBLAS_NUM_THREADS=1 python3 -B dy_rank.py > dy_rank.txt.
Uses the sparse pilot transform from dynamic.Frame. Marginals are evaluated
independently by Walsh transforms of sparse-tree columns and cross-checked
against the simulator. Bit 0 is least significant.

In the collapsed basis M = e0 a^T + diag(w) W diag(xi), where w[0]=0 and W
is the unnormalized Walsh table. With p=2**L, the path amplitudes are positive
at j<p and zero elsewhere. For L<m, nonzero k>0 in every residue mod p imply
rank p on the kicked branch. A nonzero tail a[p:] adds one. For L=m, every
k>0 active gives rank D-1 there; a row outside their span adds one exactly
if sum(a/xi) != 0. Checks below establish the support conditions numerically.
Full rank is not a certificate of costly approximation or hard readout.
"""
import json
import numpy as np
import signed, twopop as tp, dynamic as dy


def walsh(M):
    out = np.array(M, dtype=float, order='C', copy=True)
    s = 1
    while s < out.shape[-1]:
        block = out.reshape(-1, 2, s)
        x, y = block[:, 0], block[:, 1]
        x[:], y[:] = x+y, x-y
        s *= 2
    return out


def paths(D, beta, delta, L):
    xi = np.zeros(D)
    xi[0] = 1
    for i in range(L):
        n = 1 << i
        angle = beta + delta * ((np.arange(n) >> max(0, i-1)) & 1)
        xi[n:2*n] = xi[:n] * np.sin(angle)
        xi[:n] *= np.cos(angle)
    assert np.min(xi[:1 << L]) > 0 and abs(xi @ xi - 1) < 1.e-12
    return xi


def rank_and_residual(w, a, xi, L):
    """Return rank and norm of the normalized left-over row projection."""
    p, D = 1 << L, len(a)
    if p < D:
        assert np.min(np.linalg.norm(w.reshape(-1, p), axis=0)) > 1.e-13
        residual = np.linalg.norm(a[p:])
        rank = p + 1
    else:
        assert np.min(abs(w[1:])) > 1.e-13
        null = 1. / xi
        residual = abs(a @ null) / np.linalg.norm(null)
        rank = D
    assert residual > 1.e-10
    return rank, residual


def rank_one_loss(w, a, xi):
    """Power iteration on MM^T via Walsh products; residual bounds error.
    The next eigenvalue is <= ||w||^2 by the rank-one approximation e0 a^T.
    """
    def gram(x):
        y = x[0]*a + xi*walsh(w*x)
        z = w*walsh(xi*y)
        z[0] = a @ y
        return z
    x = np.zeros_like(w)
    x[0] = 1
    for _ in range(6):
        y = gram(x)
        x = y / np.linalg.norm(y)
    z = gram(x)
    lam = x @ z
    assert lam > 0.99 and w @ w < .01 and np.linalg.norm(z-lam*x) < 5.e-14
    return max(0., 1.-lam)


def inspect(row, t, settings):
    unit = signed.data(row)[-1][0]
    A, b = tp.axis(unit, .93), tp.target(unit, 0)
    z, vv, ww, _, net, pinched, _ = tp.run(A, b, [.01, t, 0., 4], True)
    r = A.r
    frame = dy.Frame(r)
    v, s = z[0]*r + vv[0], ww[0]
    a, w = frame.apply(v), frame.apply(s)
    np.testing.assert_allclose(frame.apply(a, inv=True), v, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(frame.apply(w, inv=True), s, atol=1.e-14, rtol=0.)
    assert abs(w[0]) < 1.e-14
    w[0] = 0.
    D, mass = len(w), w @ w
    m = D.bit_length()-1
    span, tri = np.linalg.qr(np.vstack((r, A.U)).T, mode='reduced')
    assert np.min(abs(np.diag(tri))) > 1.e-8
    # Z[x,j]=<x|F^T diag(w) W|j>. Project before squaring to test leakage.
    proj = walsh(frame.apply(span.T)*w)
    captured = np.sum(proj**2, axis=0)
    assert np.max(captured) <= mass+1.e-14
    cases = [(beta, delta, L) for beta,delta,d in settings
             for L in range(dy.layer_count(m, d)+1)]
    X = np.stack([paths(D, *cfg) for cfg in cases], axis=1)
    base = (a @ a)*r**2
    deph = np.zeros((D, len(cases)))
    q = np.zeros_like(deph)
    # Accumulate unconditional probabilities in blocks, with O(D*m) ancillary
    # memory at fixed block size, no D x D matrix or large SVD.
    for start in range(0, D, 64):
        ix = np.arange(start, min(start+64, D))
        I = np.zeros((len(ix), D))
        I[np.arange(len(ix)), ix] = 1
        Z = walsh(frame.apply(I)*w)
        deph[ix] = base[ix, None] + (Z*Z) @ (X*X)
        q[ix] = deph[ix] + 2*r[ix, None]*(Z @ (a[:, None]*X))
    assert min(deph.min(), q.min()) >= -1.e-14
    for P in (q, deph):
        np.testing.assert_allclose(P.sum(0), 1., rtol=0., atol=1.e-12)
    sim = dy.laws(frame, v, s, X.T)
    error = max(np.max(abs(q-sim['net'].T)), np.max(abs(deph-sim['deph'].T)))
    assert error < 1.e-13
    print('\n', row, 'exchange_time', t, 'D', D, 'span', span.shape[1], 'branch_mass %.10g' % mass,
          'min_abs_nonzero_w %.10g' % np.min(abs(w[1:])), 'max_marginal_error %.5g' % error)
    print('beta delta L rank new_row_resid leak_mass leak_fraction rank1_lost_mass TV_no_kick TV_branch_deph')
    if D <= 256:
        W = walsh(np.eye(D))
        F = frame.apply(np.eye(D)).T
    for j, (beta, delta, L) in enumerate(cases):
        xi = X[:, j]
        rank, resid = rank_and_residual(w, a, xi, L)
        lost = rank_one_loss(w, a, xi)
        leak = mass - captured @ (xi*xi)
        assert -1.e-14 < leak <= mass and lost < mass + 1.e-14
        if L == 0:
            np.testing.assert_allclose(q[:, j], net[0], atol=1.e-13, rtol=0.)
            np.testing.assert_allclose(deph[:, j], pinched[0], atol=1.e-13, rtol=0.)
            assert abs(leak) < 1.e-14
        if D <= 256:
            M = (w[:, None]*W)*xi
            M[0] = a
            sv = np.linalg.svd(M, compute_uv=False)
            assert np.count_nonzero(sv > 1.e-13) == rank
            assert abs((sv[1:] @ sv[1:])-lost) < 1.e-13
            Y = F.T @ M
            np.testing.assert_allclose((Y*Y).sum(1), q[:, j], atol=1.e-13, rtol=0.)
            assert abs(np.linalg.norm(Y-span@(span.T@Y))**2-leak) < 1.e-13
        tv0 = np.sum(abs(q[:, j]-q[:, 0]))*.5
        tvd = np.sum(abs(q[:, j]-deph[:, j]))*.5
        print('%.7f %.3g %2d %4d %.8g %.8g %.8g %.8g %.8g %.8g' %
              (beta, delta, L, rank, resid, max(leak,0.), max(leak/mass,0.), lost, tv0, tvd))


if __name__ == '__main__':
    rows = json.load(open('development.json'))
    print('First fold only. Input n counts both folds. TV_branch_deph pinches A=0 versus A!=0 before undoing F.')
    print('Leak fraction is relative to the kicked branch mass. Rank-one loss is 1 minus the largest squared singular value.')
    for case, n, seed in [('curve',4096,795365949), ('chain',65536,796427389)]:
        row = next(t for t in rows if (t['case'], t['n'], t['seed']) == (case,n,seed))
        inspect(row, 1., [(np.pi/4., 0., 0), (.15, .45, 0)])
        t, beta, delta, d = json.load(open('dy_policy.json'))['net']
        print('Selected policy depth sweep, ending at selected depth')
        inspect(row, t, [(beta, delta, d)])
