"""Compact classical comparator for ordinary rows on the half-open unit cube.

Chow--Liu forests on whole, equally quantized coordinates. Select the number
of strongest tree edges and a common symmetric prior by held-out likelihood.
No joint grid of d coordinates is allocated. A two-coordinate tree uses a
single conditional table, so at d=2 it can express any binned law.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import xlogy

# Pseudocount per pair cell. The induced pseudocount per marginal cell is B*a.
_ALPHA = np.array([1/32, 1/8, 1/2, 2, 8, 32, 128], dtype=np.float64)


def _bins(X, B, d=None):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or (d is not None and X.shape[1] != d):
        raise ValueError("Expected rows with one column per coordinate.")
    if X.size and not (X.min() >= 0 and X.max() < 1):
        raise ValueError("Expected finite observations in [0, 1).")
    return np.asarray(X.T * B, dtype=np.intp, order='C')


@dataclass
class Forest:
    B: int
    d: int
    alpha: float
    factors: tuple  # (parent or -1, coordinate, table of B times conditional mass)

    @property
    def size(self):
        """Number of stored floating-point table entries, excluding metadata."""
        return sum(t.size for _, _, t in self.factors)

    @property
    def edges(self):
        return tuple((i, j) for i, j, t in self.factors if i >= 0)

    def pdf(self, X):
        z = _bins(X, self.B, self.d)
        y = np.ones(z.shape[1])
        for i, j, t in self.factors:
            y *= t[z[j]] if i < 0 else t[z[i], z[j]]
        return y


def _tree(marg, pair, l, r, n):
    """Maximum empirical MI spanning tree by Prim, sorted by decreasing MI."""
    d = len(marg)
    if d < 2:
        return np.empty(0, dtype=np.intp)
    h = xlogy(marg, marg).sum(axis=1)
    weight = xlogy(pair, pair).sum(axis=(1, 2)) - h[l] - h[r] + n*np.log(n)
    W = np.full((d, d), -np.inf)
    W[l, r] = W[r, l] = weight
    which = np.empty((d, d), dtype=np.intp)
    which[l, r] = which[r, l] = np.arange(l.size)
    # Maintain each unused vertex's strongest edge into the current tree.
    used = np.zeros(d, dtype=bool)
    used[0] = True
    best = W[0].copy()
    parent = np.zeros(d, dtype=np.intp)
    selected = np.empty(d-1, dtype=np.intp)
    for k in range(d-1):
        v = best.argmax()
        selected[k] = which[parent[v], v]
        used[v] = True
        improve = W[v] > best
        parent[improve] = v
        best[improve] = W[v, improve]
        best[used] = -np.inf
    return selected[np.argsort(-weight[selected], kind='stable')]


def _select(mt, mv, pt, pv, l, r, n, B):
    # log p_forest = sum_i log p_i + sum_edges log(p_ij/(p_i p_j)).
    # Score all nested prefixes from their sufficient statistics.
    tree = _tree(mt, pt, l, r, n)
    total = n + B*B*_ALPHA
    lm = np.log((mt[None, :, :] + (B*_ALPHA)[:, None, None]) / total[:, None, None])
    marg_scores = np.einsum('adb,db->ad', lm, mv)
    scores = np.empty((len(_ALPHA), len(mt)))
    scores[:, 0] = marg_scores.sum(axis=1)
    if tree.size:
        lp = np.log((pt[tree][None, :, :, :] + _ALPHA[:, None, None, None])
                    / total[:, None, None, None])
        extra = np.einsum('aeij,eij->ae', lp, pv[tree])
        extra -= marg_scores[:, l[tree]] + marg_scores[:, r[tree]]
        scores[:, 1:] = scores[:, :1] + extra.cumsum(axis=1)
    i, k = np.unravel_index(scores.argmax(), scores.shape)
    uniform = -len(mt)*mv[0].sum()*np.log(B)
    if scores[i, k] <= uniform:
        return np.inf, 0
    return float(_ALPHA[i]), int(k)


def fit(X, bits):
    """Fit a normalized piecewise-constant forest density from iid continuous rows."""
    if not isinstance(bits, (int, np.integer)) or bits < 1:
        raise ValueError("bits must be a positive integer.")
    B = 1 << int(bits)
    z = _bins(X, B)
    d, n = z.shape
    if n < 4 or d == 0:
        raise ValueError("Need at least four rows and one coordinate.")
    s = 3*n//4
    l, r = np.triu_indices(d, 1)
    mt = np.empty((d, B), dtype=np.int64)
    mv = np.empty_like(mt)
    pt = np.empty((l.size, B, B), dtype=np.int64)
    pv = np.empty_like(pt)
    for i in range(d):
        mt[i] = np.bincount(z[i, :s], minlength=B)
        mv[i] = np.bincount(z[i, s:], minlength=B)
    for e, (i, j) in enumerate(zip(l, r)):
        a = z[i]*B + z[j]
        pt[e] = np.bincount(a[:s], minlength=B*B).reshape(B, B)
        pv[e] = np.bincount(a[s:], minlength=B*B).reshape(B, B)
    alpha, k = _select(mt, mv, pt, pv, l, r, s, B)
    if np.isinf(alpha):
        return Forest(B, d, alpha, ())
    m = mt + mv
    pairs = pt + pv
    adj = [[] for _ in range(d)]
    if k:
        for e in _tree(m, pairs, l, r, n)[:k]:
            i, j = int(l[e]), int(r[e])
            adj[i].append((j, pairs[e]))
            adj[j].append((i, pairs[e].T))
    # Orient each component from its lowest-numbered coordinate. Consistent
    # pair and marginal smoothing makes the law invariant to this orientation.
    seen = set()
    out = []
    for root in range(d):
        if root in seen:
            continue
        seen.add(root)
        out.append((-1, root, B*(m[root]+B*alpha)/(n+B*B*alpha)))
        stack = [root]
        while stack:
            i = stack.pop()
            for j, table in adj[i]:
                if j in seen:
                    continue
                seen.add(j)
                stack.append(j)
                out.append((i, j, B*(table+alpha)/(m[i, :, None]+B*alpha)))
    return Forest(B, d, alpha, tuple(out))
