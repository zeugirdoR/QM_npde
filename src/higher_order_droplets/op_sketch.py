"""Randomized full-law simulation with sparse tensor-train probes.

See OP_SKETCH.md for conventions, finite-sample error bounds and complexity.
The public routines require only NumPy. Run from this folder for dense tests.
"""
from itertools import product
import numpy as np


def _width(D):
    if D < 2 or D & (D-1):
        raise ValueError("Length must be a power of two >= 2")
    return D.bit_length()-1


def moment_bound(m, rank):
    """Upper bound on E[(v dot t)^4] for any fixed real unit vector v."""
    if rank < 1 or m < 1:
        raise ValueError("Use positive width and rank")
    return 3.*(1.+2./rank)**(m-1)


def probe(m, rank, rng):
    """Draw a sparse real CountSketch train. Bits are processed LSB first."""
    if min(m, rank) < 1:
        raise ValueError("Use positive width and rank")
    result = []
    incoming = 1
    for i in range(m):
        outgoing = 1 if i == m-1 else rank
        code = rng.integers(2*outgoing, size=(incoming, 2))
        result.append((code//2, 1.-2.*(code & 1), outgoing))
        incoming = outgoing
    return result


def vector(train):
    """Materialize one length-D probe. All entries are ±1."""
    state = np.zeros(1, dtype=int)
    value = np.ones(1)
    for bucket, sign, _ in train:
        value = np.concatenate((value*sign[state, 0], value*sign[state, 1]))
        state = np.concatenate((bucket[state, 0], bucket[state, 1]))
    return value


def _walsh(x):
    out = x.copy()
    step = 1
    while step < len(x):
        blocks = out.reshape(-1, 2, step)
        u, v = blocks[:, 0], blocks[:, 1]
        u[:], v[:] = u+v, u-v
        step *= 2
    return out


def returned(b, gamma, eta, train):
    """Exact Z @ t for a single sparse probe t. b includes the history signs.

    Z[k,y] = sum_j b[j] (-1)^(k dot (j xor y)) V[j,y].
    The formal k=0 row gets replaced separately when constructing a joint state.
    """
    m = _width(len(b))
    if len(train) != m:
        raise ValueError("History and probe widths must agree")
    c, s = np.cos([gamma, gamma+eta]), np.sin([gamma, gamma+eta])
    R = np.array([[c, -s], [s, c]])  # [current j, y, previous j]
    # Before bit i the work axes are previous j, incoming bucket, combined
    # high unprocessed j / low processed d. d = j XOR y.
    work = np.zeros((2, 1, len(b)))
    work[0, 0] = b
    for i, (bucket, sign, outgoing) in enumerate(train):
        block = 1 << i
        X = work.reshape(2, len(bucket), -1, 2, block)
        Y = np.zeros((2, outgoing, X.shape[2], 2, block))
        for j, d in product((0, 1), repeat=2):
            y = j ^ d
            tmp = (R[j,y,0]*X[0,:,:,j,:]+R[j,y,1]*X[1,:,:,j,:])
            tmp *= sign[:, y, None, None]
            # Distinct incoming states may collide. Accumulate every term.
            np.add.at(Y[j, :, :, d, :], bucket[:, y], tmp)
        work = Y.reshape(2, outgoing, -1)
    return _walsh(work[:, 0].sum(0))


def _address(x, theta):
    """U(theta) = controlled L, central rotation, controlled L^T in matrix order."""
    m = _width(len(x))
    z = x.copy()
    p = np.arange(len(z)//2)
    scale = 1./np.sqrt(2.)
    for inverse in (True, False):
        if not inverse:
            a, b = z[2::2], z[3::2]
            c, s = np.cos(theta), np.sin(theta)
            a[:], b[:] = c*a-s*b, s*a+c*b
        order = range(m-1)
        factor = -scale if inverse else scale
        odd = z[1::2]
        for i in reversed(order) if inverse else order:
            lo = p[(p > 0) & ((p & (1 << i)) == 0)]
            hi = lo + (1 << i)
            a, b = odd[lo], odd[hi]
            odd[lo], odd[hi] = scale*a-factor*b, factor*a+scale*b
    return z


def _tables(r):
    c, s = np.ones_like(r), np.zeros_like(r)
    v = r.copy()
    h = 1
    while h < len(r):
        lo, hi = slice(0, None, 2*h), slice(h, None, 2*h)
        z = np.hypot(v[lo], v[hi])
        np.divide(v[lo], z, out=c[hi], where=z>0.)
        np.divide(v[hi], z, out=s[hi], where=z>0.)
        v[lo] = z
        h *= 2
    return c, s


def _inverse(x, tables):
    c, s = tables
    y = x.copy()
    h = len(y)//2
    while h:
        hi = slice(h, None, 2*h)
        a, b = y[::2*h], y[hi]
        a[:], b[:] = c[hi]*a-s[hi]*b, s[hi]*a+c[hi]*b
        h //= 2
    return y


def _one(tables, w, b, u, gamma, eta, theta, train):
    ref = u @ vector(train)
    z = w * returned(b, gamma, eta, train)
    z[0] = ref
    return _inverse(_address(z, theta), tables), ref


def _normalize(raw, r, scale, guarded):
    if (guarded and scale < .5) or raw.sum() == 0.:
        return r*r
    return raw / raw.sum()


def estimate(r, w, b, u, gamma, eta, theta, samples, seed=42, rank=None, guarded=None):
    """Approximate the complete unconditional A distribution with a fixed budget.

    r is the reference root, w the Haar details with w[0]=0, b=P*xi the
    unit signed emission, and u=P*a the signed B reference row. Angles are
    half the physical Ry angles. Returns (law, worst-case expected H^2 bound).
    The same fixed number of probes is used whether the guard fires or not.
    """
    r, w, b, u = [np.asarray(x, dtype=float) for x in (r, w, b, u)]
    m = _width(len(r))
    if any(x.shape != r.shape or x.ndim != 1 or not np.isfinite(x).all()
           for x in (r, w, b, u)):
        raise ValueError("Use finite real vectors of the same size")
    alpha2, mass = u @ u, w @ w
    if r.min() < 0. or max(abs(r@r-1.), abs(w[0]), abs(b@b-1.), abs(alpha2+mass-1.)) > 1.e-10:
        raise ValueError("Invalid root, zero address, or normalization")
    if rank is None:
        rank = 2*m
    if min(rank, samples) < 1:
        raise ValueError("Positive rank and sample count required")
    K = moment_bound(m, rank)
    normal = K-1.
    safer = (12.*K-4.)*mass
    if guarded is None:
        guarded = safer < normal
    guarded = bool(guarded and alpha2 > 0.)
    bound = min(1., (safer if guarded else normal)/samples)
    tables, rng = _tables(r), np.random.default_rng(seed)
    total, ref_total = np.zeros_like(r), 0.
    for _ in range(samples):
        vec, ref = _one(tables, w, b, u, gamma, eta, theta, probe(m, rank, rng))
        total += vec*vec
        ref_total += ref*ref
    R = ref_total/(samples*alpha2) if alpha2 else 1.
    return _normalize(total, r, R, guarded), bound


# Tests below materialize small dense arrays independently of the production path.
def _bank(m, rank, count, rng):
    """Realize signs for many probes, or enumerate all random seeds when count=None."""
    state = np.zeros((1 if count is None else count, 1), dtype=int)
    signs = np.ones_like(state, dtype=float)
    incoming = 1
    for i in range(m):
        outgoing = 1 if i == m-1 else rank
        if count is None:
            code = np.array(list(product(range(2*outgoing), repeat=2*incoming)))
            num = len(code)
            code = np.tile(code, (len(signs), 1))
            signs = np.repeat(signs, num, axis=0)
            state = np.repeat(state, num, axis=0)
        else:
            code = rng.integers(2*outgoing, size=(count, 2*incoming))
        index = np.concatenate((2*state, 2*state+1), axis=1)
        chosen = np.take_along_axis(code, index, axis=1)
        state = chosen//2
        signs = np.tile(signs, (1, 2))*(1.-2.*(chosen & 1))
        incoming = outgoing
    return signs


def _dense(m, gamma, eta, theta, mass, rng, graph):
    from hm_fast import _dense_chain, _dense_haar
    from hm_graph import phase
    from op_gates import _operators
    D = 1 << m
    j = np.arange(D)
    r = rng.uniform(.1, 1., D)
    if graph and m > 2:
        r[:D//4] = 0.
    r /= np.linalg.norm(r)
    b, w, u = rng.normal(size=(3, D))
    w[0] = 0.
    w *= np.sqrt(mass)/np.linalg.norm(w)
    if graph:
        b = phase(m)*_dense_chain(m, .38, .7)[:, 0]
        u *= phase(m)
    b /= np.linalg.norm(b)
    u *= np.sqrt(1.-mass)/np.linalg.norm(u)
    H = np.array([1-2*(k.bit_count() & 1) for k in j])[j[:, None] & j]
    Z = H*((H*b)@_dense_chain(m, gamma, eta))
    X = w[:, None]*Z
    X[0] = u
    J = _dense_haar(r).T@sum(_operators(D, theta))@X
    return (r, w, b, u), Z, J


def _test_moments():
    rng = np.random.default_rng(238745)
    m, rank = 3, 2
    T = _bank(m, rank, None, rng)
    D = 1 << m
    assert len(T) == 65536
    cov = T.T @ T / len(T)
    assert np.array_equal(cov, np.eye(D))
    # Exact fourth tensor over all random seeds at this size.
    B = (T[:, :, None]*T[:, None, :]).reshape(len(T), D*D)
    fourth = (B.T@B/len(T)).reshape((D,)*4)
    v = np.vstack((np.eye(D), np.ones((1,D)), rng.normal(size=(64, D))))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ratios = np.einsum('ijkl,ni,nj,nk,nl->n', fourth, v, v, v, v)
    K = moment_bound(m, rank)
    assert np.max(ratios) <= K+1.e-10
    cfg = (.36, .82, -.57)
    (r, w, b, u), _, J = _dense(m, *cfg, .04, rng, True)
    q = np.sum(J**2, axis=1)
    Y = (T@J.T)**2
    R = (T@u)**2/(u@u)
    delta = Y-R[:, None]*q
    perp = q-(J@u)**2/(u@u)
    assert np.max(abs(Y.mean(0)-q)) < 1.e-12
    assert np.all(np.mean(delta**2, axis=0) <= 2*K*q*perp+1.e-12)
    print("Exhaustive m=3, rank=2. All 65,536 equally likely hash/sign assignments.")
    print(f"Max covariance error {abs(cov-np.eye(D)).max():.3g}. Full fourth tensor evaluated.")
    print(f"Fourth moment on {len(v)} fixed unit vectors: maximum {ratios.max():.7g}, bound {K:.7g}.")
    print(f"Unbiased raw cell error {abs(Y.mean(0)-q).max():.3g}. All reference-relative moment checks passed.")


def _test_circuit():
    rng = np.random.default_rng(9118653)
    errors = np.zeros(3)
    count = 0
    for m in range(1, 9):
        for gamma, eta, theta, graph in [(.35, 1.2, .52, True),
                                          (.77, -.58, -.24, False),
                                          (0., np.pi/2, .71, True), (.41, 0., 0., False)]:
            args, Z, J = _dense(m, gamma, eta, theta, .33, rng, graph)
            r, w, b, u = args
            tables = _tables(r)
            raw = np.zeros_like(r)
            for rank in (1, 3, 2*m):
                train = probe(m, rank, rng)
                t = vector(train)
                zx = returned(b, gamma, eta, train)
                y, _ = _one(tables, w, b, u, gamma, eta, theta, train)
                errors[0] = max(errors[0], np.max(abs(zx-Z@t)))
                errors[1] = max(errors[1], np.max(abs(y-J@t)))
                count += 1
            rng_small = np.random.default_rng(782)
            for _ in range(7):
                t = vector(probe(m, 2*m, rng_small))
                raw += (J@t)**2
            q, _ = estimate(*args, gamma, eta, theta, 7, seed=782, guarded=False)
            errors[2] = max(errors[2], np.max(abs(q-raw/raw.sum())))
    assert max(errors) < 1.e-11
    print(f"Dense comparisons, m=1..8. {count} probe contractions on 32 circuits.")
    print("Graph and arbitrary signed histories, eta=0, positive, negative and pi/2. Root zeros included.")
    for key, val in zip(("Zt", "complete projected state", "normalized 7-probe law"), errors):
        print(f"Maximum absolute error, {key}: {val:.6e}")


def _experiment():
    # For replication efficiency form the small dense J once, then J @ t.
    # The preceding test checks that this equals the fast contraction.
    rng = np.random.default_rng(792194)
    m, rank, repeats, cap = 6, 12, 256, 128
    cfg = (.42, .76, .48)
    T = _bank(m, rank, repeats*cap, rng)
    K = moment_bound(m, rank)
    print("Finite-budget illustration on synthetic graph states. D=64, rank=12, 256 replicates.")
    print("Each row holds its state fixed. Within a state, larger budgets reuse independent probe prefixes.")
    print("W2    probes   mean_H2_plain   mean_H2_guard   guard_rate   guard_bound")
    for mass in (.001, .04, .4):
        (r,w,b,u), _, J = _dense(m, *cfg, mass, rng, True)
        q = np.sum(J*J, axis=1)
        Y = ((T@J.T)**2).reshape(repeats, cap, -1)
        R = ((T@u)**2/(u@u)).reshape(repeats, cap)
        for S in (1, 4, 16, 64, 128):
            total = Y[:, :S].sum(1)
            normal = total/total.sum(1, keepdims=True)
            guard = R[:, :S].mean(1) < .5
            alt = np.where(guard[:, None], r*r, normal)
            def loss(law):
                return np.mean(.5*np.sum((np.sqrt(law)-np.sqrt(q))**2, 1))
            bound = min(1., (12.*K-4.)*mass/S)
            print(f"{mass:5.3f} {S:6d} {loss(normal):15.7e} {loss(alt):15.7e} "
                  f"{guard.mean():12.6f} {bound:13.6e}")
    print("The loss measures simulation error against the exact circuit law, not inference risk.")


if __name__ == "__main__":
    _test_moments()
    _test_circuit()
    _experiment()
