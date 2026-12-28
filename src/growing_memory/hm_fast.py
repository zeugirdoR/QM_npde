"""Exact subquadratic readout for the signed history circuit.

The public APIs are signed_overlap, ancestor_gram, ancestor_dots and marginal.
See HM_FAST.md for conventions and proof. Production functions need only NumPy.
Run this file from the experiment directory to check against dense matrices.
"""
import numpy as np


def _real_vector(v):
    v = np.asarray(v)
    if v.ndim != 1 or np.iscomplexobj(v) or len(v) < 2 or len(v) & (len(v)-1):
        raise ValueError("Use a real vector of length 2**m with m >= 1")
    if not np.all(np.isfinite(v)):
        raise ValueError("All entries must be finite")
    return v.astype(float, copy=False)


def _walsh(v):
    """Unnormalized H with H^2 = D I."""
    x = np.array(v, copy=True, order="C")
    d = 1
    while d < len(x):
        a = x.reshape(-1, 2, d)
        l, r = a[:, 0], a[:, 1]
        l[:], r[:] = l+r, l-r
        d *= 2
    return x


def _overlap(b, u, gamma, eta):
    # b and u can be unnormalized, signed, and unrelated. Weight by i^popcount.
    D = len(b)
    m = D.bit_length()-1
    ids = np.arange(D)
    phase = np.ones(D, complex)
    for i in range(m):
        half = 1 << i
        phase[half:2*half] = 1j*phase[:half]
    acc = np.zeros(D, complex)
    c = np.cos([gamma, gamma+eta])
    s = np.sin([gamma, gamma+eta])
    # Fix y_1, y_3, ... . At odd i the weight is j-only, at even i d-only.
    for label in range(1 << (m//2)):
        src = b*phase
        ref = u*phase.conj()
        dest = phase.conj()
        for i in range(m):
            bit = (ids >> i) & 1
            if i & 1:
                value = (label >> (i//2)) & 1
                prev = (ids >> (i-1)) & 1
                ref[bit != value] = 0.
                src *= np.where(bit == value, c[prev], s[prev])
            else:
                prev = 0 if i == 0 else ((ids >> (i-1)) & 1) ^ ((label >> (i//2-1)) & 1)
                dest *= np.where(bit == 0, c[prev], s[prev])
        acc += dest*_walsh(_walsh(src)*_walsh(ref))/D
    # The original problem is real. The complex scalars merely encode signs.
    return _walsh(acc.real)


def signed_overlap(b, u, gamma, eta):
    """Return all <u,D_k V(gamma,eta)^T D_k b>, including the formal row k=0.

    Pass b=P*xi and u=P*a, with P already applied to both vectors. Angles are
    half the Ry angle. The exceptional *actual* reference row is u, not z_0.
    """
    b, u = _real_vector(b), _real_vector(u)
    if len(b) != len(u):
        raise ValueError("b and u must have equal lengths")
    return _overlap(b, u, gamma, eta)


def _low_reference(x, gamma, eta):
    """Apply D_l V_low^T D_l to each row, with l the top low bit."""
    out = x.copy()
    n = x.shape[-1].bit_length()-1
    out[:, 1 << (n-1):] *= -1.
    for i in reversed(range(n)):
        half = 1 << i
        prev = (np.arange(half) >= half//2) if i else 0
        angle = gamma + eta*prev
        c, s = np.cos(angle), np.sin(angle)
        block = out.reshape(-1, 2, half)
        a, b = block[:, 0], block[:, 1]
        a[:], b[:] = c*a+s*b, c*b-s*a
    out[:, 1 << (n-1):] *= -1.
    return out


def _high_weight(q, run, t, f, g, eta):
    """Contraction on t high bits after low endpoints f,g, omitting Walsh signs."""
    if run == 0:
        return 1. if f == g or t == 0 else np.cos(eta)
    if f == g:
        return 0.
    # The signs along consecutive disagreements telescope to the endpoints.
    last = 2*((q >> (run-1)) & 1)-1
    stop = np.cos(eta) if run < t else 1.
    return (f-g)*last*(np.sin(eta)**run)*stop


def ancestor_gram(b, gamma, eta):
    """Yield (n, G) for n=2..m. Each G occupies D real entries.

    For R=2**n, G[p,v]=<z_(p*R+R/2), z_(p*R+v)> with z_k=D_k V^T D_k b.
    v=0 and v=R/2 are formal extra entries, not strict descendants. Stream
    levels to keep O(D) working memory. No fixed normalization of b is needed.
    """
    b = _real_vector(b)
    m = len(b).bit_length()-1
    for n in range(2, m+1):
        t = m-n
        R, H = 1 << n, 1 << t
        endpoint = np.arange(R) >= R//2
        left = [b.reshape(H, R)*(endpoint == f) for f in (0, 1)]
        right = [_low_reference(x, gamma, eta) for x in left]
        level = np.zeros((H, R))
        for run in range(t+1):
            mask = (1 << run)-1
            term = np.zeros(R)
            for q in range(H):
                other = q ^ mask
                for f in (0, 1):
                    c = _high_weight(q, run, t, f, 0, eta)
                    s = _high_weight(q, run, t, f, 1, eta)
                    if c != 0. or s != 0.:
                        u = c*right[0][other] + s*right[1][other]
                        term += _overlap(left[f][q], u, gamma, eta)
            signs = np.fromiter((1-2*((p & mask).bit_count() & 1) for p in range(H)),
                                dtype=float, count=H)
            level += signs[:, None]*term
        yield n, level


def ancestor_dots(b, gamma, eta):
    """Return the compact D by m table in hm_core.cpp convention, using O(Dm) space."""
    b = _real_vector(b)
    out = np.zeros((len(b), len(b).bit_length()-1))
    for n, level in ancestor_gram(b, gamma, eta):
        ids = np.arange(len(b))
        strict = (ids % (1 << (n-1))) != 0
        out[strict, n-1] = level.ravel()[strict]
    return out


def _haar_tables(r):
    c, s = np.ones_like(r), np.zeros_like(r)
    u = r.copy()
    step = 1
    while step < len(r):
        hi = slice(step, None, 2*step)
        lo = slice(0, None, 2*step)
        norm = np.hypot(u[lo], u[hi])
        np.divide(u[lo], norm, where=norm > 0., out=c[hi])
        np.divide(u[hi], norm, where=norm > 0., out=s[hi])
        u[lo] = norm
        step *= 2
    return c, s


def _inverse(x, tables, squares=False):
    """Sparse inverse Haar. With squares=True use squared matrix entries."""
    y = x.copy()
    c, s = tables
    step = len(x)//2
    while step:
        hi = slice(step, None, 2*step)
        lo = slice(0, None, 2*step)
        a, b = y[lo], y[hi]
        p, q = c[hi], s[hi]
        if squares:
            a[:], b[:] = p*p*a+q*q*b, q*q*a+p*p*b
        else:
            a[:], b[:] = p*a-q*b, q*a+p*b
        step //= 2
    return y


def marginal(r, w, b, u, gamma, eta):
    """Return unconditional A probabilities, without clipping or renormalizing.

    r is the nonnegative unit reference root, w contains Haar detail amplitudes
    (w[0]=0), b is the unit signed history P*xi, u=P*a is the reference row.
    Require ||u||^2+||w||^2=1. See HM_FAST.md for the derivation.
    """
    r, w, b, u = map(_real_vector, (r, w, b, u))
    if len({len(r), len(w), len(b), len(u)}) != 1:
        raise ValueError("All input vectors must have equal lengths")
    if min(r) < 0. or max(abs(r@r-1.), abs(b@b-1.), abs(w[0]), abs(w@w+u@u-1.)) > 1.e-10:
        raise ValueError("Inconsistent root or joint normalization")
    tables = _haar_tables(r)
    cross = _inverse(w*_overlap(b, u, gamma, eta), tables)
    out = (u@u)*r*r + 2.*r*cross + (b@b)*_inverse(w*w, tables, squares=True)
    for n, level in ancestor_gram(b, gamma, eta):
        R = 1 << n
        anc = np.zeros_like(w)
        anc[R//2::R] = w[R//2::R]
        desc = w*level.ravel()
        desc[::R//2] = 0.
        out += 2.*_inverse(anc, tables)*_inverse(desc, tables)
    return out


# Independent dense checks below. These are intentionally outside the algorithm.
def _dense_chain(m, gamma, eta):
    D = 1 << m
    V = np.eye(D)
    for i in range(m):
        step = 1 << i
        lo = np.where((np.arange(D) & step) == 0)[0]
        hi = lo+step
        prev = ((lo >> (i-1)) & 1) if i else np.zeros(len(lo))
        angle = gamma+eta*prev
        c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
        V[lo], V[hi] = c*V[lo]-s*V[hi], s*V[lo]+c*V[hi]
    return V


def _dense_haar(r):
    F = np.eye(len(r))
    for i in range(len(r).bit_length()-1):
        step = 1 << i
        lo = np.arange(0, len(r), 2*step)
        hi = lo+step
        theta = np.arctan2(F[hi]@r, F[lo]@r)
        c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
        F[lo], F[hi] = c*F[lo]+s*F[hi], c*F[hi]-s*F[lo]
    return F


def checks():
    from hm_graph import phase
    rng = np.random.default_rng(37093)
    worst = np.zeros(5)
    counts = np.zeros(3, dtype=int)
    for m in range(1, 9):
        D = 1 << m
        idx = np.arange(D)
        H = np.array([1-2*(i.bit_count() & 1) for i in idx])[idx[:, None] & idx]
        for gamma, eta, graph in ((.35, 1.2, False), (0., np.pi/2, False),
                                  (.93, 0., False), (.73, -.49, False), (.52, .37, True)):
            b, u, w = rng.normal(size=(3, D))
            if graph:
                b = phase(m)*_dense_chain(m, .37, .19)[:, 0]
                u *= phase(m)
            b /= np.linalg.norm(b)
            w[0] = 0.
            norm = np.sqrt(u@u+w@w)
            u /= norm
            w /= norm
            r = rng.uniform(.1, 1., size=D)
            if graph:
                r[:max(1, D//4)] = 0.
            r /= np.linalg.norm(r)
            F = _dense_haar(r)
            V = _dense_chain(m, gamma, eta)
            Z = H*((H*b)@V)
            actual = w[:, None]*Z
            actual[0] = u
            expected = ((F.T@actual)**2).sum(1)
            dense = Z@Z.T
            lam_err = np.max(abs(signed_overlap(b, u, gamma, eta)-Z@u))
            gram_err = 0.
            for n, level in ancestor_gram(b, gamma, eta):
                R = 1 << n
                P = np.arange(D//R)[:, None]*R
                gram_err = max(gram_err, np.max(abs(level-dense[P+R//2, P+np.arange(R)])))
                counts[1] += level.size
            dots = ancestor_dots(b, gamma, eta)
            ref = np.zeros_like(dots)
            for k in range(1, D):
                for j in range((k & -k).bit_length(), m):
                    ancestor = (k >> (j+1) << (j+1))+(1 << j)
                    ref[k, j] = dense[k, ancestor]
                    counts[2] += 1
            dots_err = np.max(abs(dots-ref))
            pred = marginal(r, w, b, u, gamma, eta)
            assert np.min(pred) >= -1.e-12
            worst = np.maximum(worst, (lam_err, gram_err, dots_err,
                                       np.max(abs(pred-expected)), abs(pred.sum()-1.)))
            counts[0] += 1
    assert np.max(worst) < 1.e-11, worst
    print("Dense checks, seed 37093, m=1..8, D=2..256.")
    print("32 arbitrary signed histories and references, plus 8 graph-phase cases with root zeros.")
    print("Return angles include eta=0, eta=pi/2, positive and negative history dependence.")
    print(f"{counts[0]} states, {counts[1]} level entries, {counts[2]} strict ancestor products.")
    print("Maximum absolute errors")
    for label, error in zip(("signed overlap", "level Gram", "compact ancestor table",
                             "full A marginal", "total mass"), worst):
        print(f"  {label:26s} {error:.6e}")
    print("All comparisons passed. No clipping or renormalization.")


if __name__ == "__main__":
    checks()
