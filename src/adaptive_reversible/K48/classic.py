"""Classical fits for independent Z observations. No oracle, labels or source parameters.

All three methods map (N,8) count arrays in Qiskit's little-endian order to
(N,8) nonnegative unit square-root densities. Call methods individually for
timing. Quadrature setup occurs inside bayes(), with no persistent disk cache.
"""
import numpy as np

_BITS = (np.arange(8)[:, None] >> np.arange(3)) & 1
_CENTERS = (1.50, 1.57, 1.50)
_EDGES = ((0, 1, 2), (1, 2, 0))  # target, control, independent singleton


def _counts(counts):
    x = np.asarray(counts, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or x.min() < 0 or x.sum(1).min() <= 0:
        raise ValueError("Expected a nonempty N-by-8 nonnegative count matrix with positive row sums")
    return x


def empirical(counts):
    """Unconstrained histogram."""
    x = _counts(counts)
    return np.sqrt(x / x.sum(axis=1, keepdims=True))


def _pair(x, i, j):
    z = _BITS[:, i] + 2 * _BITS[:, j]
    return z, x @ np.eye(4)[z]


def bic(counts):
    """Positive maximum-likelihood graph densities selected by per-row BIC.

    For an edge, the pair is an unrestricted four-cell table and the third
    coordinate is independent. BIC parameter counts are 3, 4 and 4.
    """
    x = _counts(counts)
    n = x.sum(1)
    f = x / n[:, None]
    p = f @ _BITS
    m = np.where(_BITS[None, :, :], p[:, None, :], 1. - p[:, None, :])
    models = [m.prod(2)]
    for i, j, h in _EDGES:
        z, pair = _pair(f, i, j)
        models.append(pair[:, z] * m[:, :, h])
    q = np.stack(models, axis=1)
    v = -2 * np.einsum('ni,nki->nk', x, np.log(np.maximum(q, 1.e-300)))
    v += np.log(n)[:, None] * np.array([3., 4., 4.])
    return np.sqrt(q[np.arange(len(x)), v.argmin(1)])


def _rule(order):
    # Gauss-Legendre in prior-standardized coordinates u in [-1,1].
    u, w = np.polynomial.legendre.leggauss(order)
    return u, w * np.cos(.5 * np.pi * u) ** 2


def _integrals(x, amps, prior):
    # The integrals include the full count log-likelihood, dropping its
    # combinatorial constant shared by every graph. Chunk to cap peak storage.
    logp = 2. * np.log(amps)
    logw = np.log(prior)
    z = np.empty(len(x))
    means = np.empty_like(x)
    step = max(1, (2**20) // len(prior))
    for lo in range(0, len(x), step):
        b = slice(lo, lo + step)
        w = np.einsum('ni,ki->nk', x[b], logp)
        w += logw
        mx = w.max(axis=1)
        np.subtract(w, mx[:, None], out=w)
        np.exp(w, out=w)
        s = w.sum(axis=1)
        z[b] = mx + np.log(s)
        means[b] = np.einsum('nk,ki->ni', w, amps) / s[:, None]
    return z, means


def bayes(counts, *, order=112):
    """Prior-aware Bayes action for squared Hellinger loss via quadrature.

    Each source is analyzed separately under equal prior mass for the null,
    01 and 12 graphs. Marginal priors match the balanced design. No fixed
    cross-source totals or source-specific hints are supplied. Angles have
    the public strong-source cosine-squared priors with both signs included.
    The normalized posterior mean of sqrt(p) minimizes E[H^2 | counts].
    This need not be the minimizer of posterior mean H. Test both observables.
    """
    x = _counts(counts)
    u, weights = _rule(order)
    theta = np.r_[-.22 + .08*u, .22 + .08*u]
    prior2 = np.outer(weights, np.tile(.5*weights, 2)).ravel()
    z1, means1 = [], []
    for q, center in enumerate(_CENTERS):
        angle = .5 * (center + .20 * u)
        root = np.column_stack((np.cos(angle), np.sin(angle)))
        freq = x @ np.eye(2)[_BITS[:, q]]
        z, m = _integrals(freq, root, weights)
        z1.append(z)
        means1.append(m[:, _BITS[:, q]])
    evidence = [sum(z1)]
    means = [means1[0] * means1[1] * means1[2]]
    for i, j, h in _EDGES:
        # Conditional target half-angles alpha_i/2 +/- theta are correlated.
        # Integrate in independent (alpha_i,theta) coordinates, not in the
        # two conditional frequencies. The other two alpha factors separate.
        half = .5 * (_CENTERS[i] + .20*u[:, None])
        a0, a1 = (half + theta).ravel(), (half - theta).ravel()
        root = np.column_stack((np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)))
        idx, table = _pair(x, i, j)
        z, m = _integrals(table, root, prior2)
        evidence.append(z + z1[j] + z1[h])
        means.append(m[:, idx] * means1[j] * means1[h])
    e = np.column_stack(evidence)
    weights = np.exp(e - e.max(1, keepdims=True))
    root = np.einsum('nk,nki->ni', weights, np.stack(means, axis=1))
    return root / np.linalg.norm(root, axis=1, keepdims=True)


def estimate(counts):
    """Fit all independent-copy baselines without access to held-out truth."""
    return {'empirical': empirical(counts), 'bic': bic(counts), 'bayes': bayes(counts)}
