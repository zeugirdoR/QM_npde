"""Independent path checks for the two conditional rotation chains.

Run OPENBLAS_NUM_THREADS=1 python3 -B rc_paths.py > rc_paths.txt here.
No hardware or shots. The fitted examples use the first fold of two development
rows. The script sums all output labels in blocks and never postselects.
The intermediate dephaser pinches B on the entire state, including A=0.

Write xi=V1|0>, T=V2 and h(k,y)=(-1)^(k dot y). For k!=0 the B amplitudes
are R[k,j]=h(k,j) sum_y h(k,y) xi[y] T[y,j]. Their path-diagonal probabilities
are sum_y xi[y]^2 T[y,j]^2, independent of k. In particular T[:,0]=V2|0>.
Signed cross terms are coherent probabilities minus the corresponding diagonal.
The effective number of paths is the inverse participation ratio of normalized
path-diagonal weights. It counts paths at the indicated output only. The
amplitude ratio (sum |h|)^2 / sum h^2 is also reported. A concentrated diagonal
can still have substantial coherent interference from weak paths.

The k=0 row stays a. Its coherence with a kicked row after intermediate pinching
is sum_y a[y] xi[y] T[y,y], not zero. For two kicked rows k,l, the dephased
overlap is the expectation over y~xi^2 of
    product_{i:(k xor l)_i=1} cos(2*(gamma+eta*y_{i-1})).
This follows by summing over the final label j, since T[y,j]^2 factorizes into
bit-flip probabilities given y. Below this kernel is evaluated by a two-state
recursion, and the coherent law by direct blocked Walsh transforms. A small
literal sum over Kraus branches checks both calculations independently.
"""
import json
from pathlib import Path
import numpy as np
import dynamic as dy
import signed
import twopop as tp


def hadamard(x):
    a = np.array(x, dtype=float, order='C', copy=True)
    n = 1
    while n < a.shape[-1]:
        q = a.reshape(-1, 2, n)
        b, c = q[:, 0], q[:, 1]
        b[:], c[:] = b+c, b-c
        n *= 2
    return a


def apply_V(rows, beta, delta, reverse_power=0):
    """Rows are kets. Reverse with entrywise second or fourth powers if requested."""
    a = np.array(rows, dtype=float, order='C', copy=True)
    m = a.shape[-1].bit_length()-1
    for i in (reversed(range(m)) if reverse_power else range(m)):
        n = 1 << i
        t = beta + delta * ((np.arange(n) >> max(0, i-1)) & 1)
        c, s = np.cos(t), np.sin(t)
        q = a.reshape(-1, 2, n)
        b, d = q[:, 0], q[:, 1]
        if reverse_power:
            c, s = c**reverse_power, s**reverse_power
            b[:], d[:] = c*b+s*d, s*b+c*d
        else:
            b[:], d[:] = c*b-s*d, s*b+c*d
    return a


def pinched_kernel(m, beta, delta, gamma, eta):
    z = np.arange(1 << m)
    u, v = np.ones(len(z)), np.zeros(len(z))
    diag = np.ones(len(z))
    for i in range(m):
        odd = (z >> i) & 1
        x = u*np.where(odd, np.cos(2*gamma), 1.)
        y = v*np.where(odd, np.cos(2*(gamma+eta)), 1.)
        u = x*np.cos(beta)**2 + y*np.cos(beta+delta)**2
        v = x*np.sin(beta)**2 + y*np.sin(beta+delta)**2
        prev = ((z >> (i-1)) & 1) if i else 0
        diag *= np.cos(gamma+eta*prev)
    return u+v, diag


def tree_coefficients(frame, w):
    """For each outcome x, list the m non-reference wavelets in F|x>."""
    x = np.arange(len(w))
    gain = np.ones(len(x))
    indices, values = [], []
    for i in range(frame.m):
        n = 1 << i
        k = (x & (-2*n)) + n
        c, s = frame.c[k], frame.s[k]
        indices.append(k)
        values.append(w[k]*gain*np.where(x & n, c, -s))
        gain *= np.where(x & n, s, c)
    np.testing.assert_allclose(gain, frame.r, rtol=0., atol=1.e-14)
    return np.array(indices), np.array(values)


def literal(frame, a, w, angles):
    """Small-system amplitude and Kraus sums using explicit rotation matrices."""
    D = len(w)
    beta, delta, gamma, eta = angles
    def chain(start, inc):
        mat = np.eye(D)
        for i in range(frame.m):
            layer = np.zeros((D, D))
            for z in range(D):
                t = start + inc*(((z >> (i-1)) & 1) if i else 0)
                layer[z, z] = np.cos(t)
                layer[z ^ (1 << i), z] = (-1 if z & (1 << i) else 1)*np.sin(t)
            mat = layer @ mat
        return mat
    V1, V2 = chain(beta, delta), chain(gamma, eta)
    mid = np.zeros((D, D))
    mid[0] = a
    operators = [np.eye(D)]
    for k in range(1, D):
        mask = np.diag([(-1.)**((k & y).bit_count()) for y in range(D)])
        mid[k] = w[k]*(mask @ V1[:, 0])
        operators.append(mask @ V2.T)
    paths = []
    for y in range(D):
        B = np.stack([mid[k, y]*operators[k][:, y] for k in range(D)])
        paths.append(frame.apply(B.T, inv=True).T)
    paths = np.array(paths)
    return (paths.sum(0)**2).sum(1), (paths**2).sum((0, 2))


def tv(x, y):
    return .5*np.abs(x-y).sum()


def compare(frame, a, w, angles, verbose=True):
    D = len(w)
    beta, delta, gamma, eta = angles
    assert abs(w[0]) < 1.e-14 and abs(w@w+a@a-1) < 1.e-12
    mass = w @ w
    e0 = np.zeros(D)
    e0[0] = 1.
    xi, psi = apply_V(e0, beta, delta), apply_V(e0, gamma, eta)
    diag = apply_V(xi*xi, gamma, eta, reverse_power=2)
    fourth = apply_V(xi**4, gamma, eta, reverse_power=4)
    effective = np.divide(diag**2, fourth, out=np.zeros(D), where=fourth>0)
    assert effective.min() >= 0 and effective.max() <= D+1.e-10
    h = xi*psi
    p0 = hadamard(h)
    d0 = h @ h
    assert abs(diag[0]-d0) < 1.e-13
    ref = (a @ a)*frame.r**2
    q2, q1 = np.zeros(D), np.zeros(D)
    norm, condtv, dist = np.zeros(D), np.zeros(D), np.zeros(D)
    # Each block contains columns of R. Only the weighted k>0 rows enter.
    pop = np.array([(-1.)**int(k).bit_count() for k in range(D)])
    allk = np.arange(D)
    for start in range(0, D, 64):
        j = np.arange(start, min(start+64, D))
        I = np.zeros((len(j), D))
        I[np.arange(len(j)), j] = 1.
        R = hadamard(apply_V(I, gamma, eta)*xi)*pop[allk & j[:, None]]
        if not start:
            np.testing.assert_allclose(R[0], p0, atol=1.e-13, rtol=0.)
        R2 = R**2
        norm += R2.sum(0)
        condtv += .5*np.abs(R2-diag[j, None]).sum(0)
        dist[j] = R2 @ (w*w)
        out = frame.apply(R*w, inv=True)
        q2 += np.sum(out**2, axis=0)
        q1 += 2*frame.r*(a[j] @ out)
    q = ref+q2+q1
    kernel, diag_T = pinched_kernel(frame.m, *angles)
    g = a @ (xi*diag_T)
    kk, coeff = tree_coefficients(frame, w)
    v2 = np.zeros(D)
    for k, z in zip(kk, coeff):
        v2 += z*np.sum(coeff*kernel[kk ^ k], axis=0)
    v1 = 2*frame.r*g*np.sum(coeff, axis=0)
    qp = ref+v2+v1
    np.testing.assert_allclose(norm, 1., rtol=0., atol=1.e-12)
    np.testing.assert_allclose([q.sum(), qp.sum(), diag.sum()], 1., rtol=0., atol=1.e-12)
    np.testing.assert_allclose([v2.sum(), q2.sum(), dist.sum()], mass, rtol=0., atol=1.e-12)
    assert min(q.min(), qp.min(), v2.min()) >= -1.e-14
    if D <= 16:
        qlit, plit = literal(frame, a, w, angles)
        np.testing.assert_allclose(q, qlit, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(qp, plit, atol=1.e-13, rtol=0.)
    if not verbose:
        return q, qp
    k = np.argmax(w*w)
    contrib = pop[allk & k]*h
    assert abs(contrib.sum()-p0[k]) < 1.e-12
    pbar = dist[0]/mass
    print('  D', D, 'total kicked mass %.12g' % mass, 'largest-weight k', k)
    print('  j=0 paths with nonzero products', np.count_nonzero(h), 'effective count %.9g' %
          (d0*d0/np.sum(h**4)), 'largest diagonal share %.9g' % (np.max(h*h)/d0))
    print('  j=0 squared absolute-amplitude sum over diagonal %.9g' % (np.sum(abs(h))**2/d0))
    print('  all j mean effective count weighted by diagonal probability %.9g' % (diag @ effective))
    print('  k=%d j=0 signed amplitudes positive %.12g negative %.12g sum %.12g' %
          (k, contrib[contrib>0].sum(), contrib[contrib<0].sum(), p0[k]))
    print('  k=%d j=0 P(coherent) %.12g diagonal %.12g cross %.12g' %
          (k, p0[k]**2, d0, p0[k]**2-d0))
    print('  weighted k>0 j=0 conditional P(coherent) %.12g diagonal %.12g cross %.12g' %
          (pbar, d0, pbar-d0))
    print('  k>0 j=0 joint mass coherent %.12g diagonal %.12g cross %.12g' %
          (dist[0], mass*d0, dist[0]-mass*d0))
    print('  all j weighted conditional TV within k>0 %.12g, joint k>0 TV %.12g' %
          ((w*w)@condtv/mass, (w*w)@condtv))
    print('  all j B marginal TV %.12g, A marginal TV %.12g' %
          (tv(dist, mass*diag), tv(q, qp)))
    print('  half L1 differences of A terms: reference-kick %.12g, kick-kick %.12g (not additive)' %
          (tv(q1,v1), tv(q2,v2)))
    q1_return = 2*frame.r*a[0]*frame.apply(w*p0, inv=True)
    print('  A TV if reference interference retained only at j=0 %.12g' % tv(q1, q1_return))
    print('  max A normalization error %.3g, max kicked-row normalization error %.3g' %
          (max(abs(q.sum()-1), abs(qp.sum()-1)), np.max(abs(norm-1))))
    if D == 2:
        print('  j=0 paths', np.round(contrib, 12), 'A coherent', np.round(q,12),
              'A mid-dephased', np.round(qp,12))
    return q, qp


def main(cfg):
    print('Small witness: one bit, full exchange, beta=gamma=pi/4, delta=eta=0.')
    a, w = np.eye(2)/np.sqrt(2.)
    q, qp = compare(dy.Frame(np.ones(2)/np.sqrt(2.)), a, w, (np.pi/4,0.,np.pi/4,0.))
    np.testing.assert_allclose([q,qp], [[.5,.5],[.25,.75]], rtol=0., atol=1.e-13)
    rng = np.random.default_rng(704771)
    for m in range(1, 5):
        D = 1 << m
        for _ in range(3):
            r = rng.uniform(size=D)
            r /= np.linalg.norm(r)
            z = rng.normal(size=(2,D))
            z[1,0] = 0.
            a, w = z/np.linalg.norm(z)
            compare(dy.Frame(r), a, w, rng.uniform(-1.,1.,4), verbose=False)
    print('12 independent dense amplitude/Kraus checks through four bits passed, tolerance 1e-13.')
    print('Development examples. First fold only. Policy [t,beta,delta,gamma,eta]', cfg)
    rows = json.loads(Path('development.json').read_text())
    for name, n, seed in [('curve',4096,795365949), ('chain',65536,796427389)]:
        row = next(t for t in rows if (t['case'], t['n'], t['seed']) == (name,n,seed))
        print(row)
        unit = signed.data(row)[-1][0]
        ax = tp.axis(unit, .93)
        frame = dy.Frame(ax.r)
        v, s = dy.seed(ax, tp.target(unit, 0), cfg[0])
        a, w = dy.fields(frame, v[0], s[0])
        q, qp = compare(frame, a, w, cfg[1:])
        import recombine as rc
        check = rc.laws(frame, v[0], s[0], cfg[1:])
        err = max(abs(q-check['net'][0]).max(), abs(qp-check['deph'][0]).max())
        assert err < 1.e-13
        print('  max deviation from transfer calculation %.3g' % err)


if __name__ == '__main__':
    main(json.loads(Path('rc_policy.json').read_text())['net'])
