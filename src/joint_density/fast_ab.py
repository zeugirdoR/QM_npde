"""Exact joint density via convolutions on (Z_B)^d for staggered scattering.

The production law stores O(r D) complex numbers and takes O(r² D log D)
arithmetic, where r is the number of shifted vectors plus at most three.
Only the self-test constructs a two-memory matrix.
"""
import numpy as np
import overlap
from roots import Grid


def law(g, s, mode='AB', route=True):
    """Return all probabilities of the coordinatewise sum of the two outcomes."""
    N = g.M
    dims = (g.B,) * g.d
    axes = tuple(range(-g.d, 0))
    s = np.asarray(s).reshape(-1)
    if not np.isrealobj(s) or s.size != N or not abs(np.dot(s, s) - 1) < 1e-9:
        raise ValueError("Expected a real unit vector with one amplitude per cell.")
    s = s.astype(float, copy=False)

    def fft(x):
        return np.fft.fftn(x.reshape((-1,) + dims), axes=axes).reshape(x.shape)

    def inverse(x):
        return np.fft.ifftn(x.reshape(dims)).ravel()

    v = np.fft.ifftn(s.reshape(dims), norm='ortho').ravel()
    U, C, h = overlap.factors(v, overlap.sequence(mode, g.m))
    # W[a,b] = sum_i A[i,a] B[i,b] + t[a+b]. No conjugation on B.
    B = fft(U.T) / np.sqrt(N)
    A = C.T @ B
    t = fft(h) / N
    if route:
        d = s.copy()
        d[0] += 1 if s[0] >= 0 else -1
        d /= np.linalg.norm(d)
        # W d includes a convolution with d(-x). d is real.
        wd = (B @ d) @ A + inverse(fft(t) * fft(d).conj())
        A = np.vstack((A, -2 * wd))
        B = np.vstack((B, d))

    # For fixed x=a+b, t[x] is constant on the entire sum. Interference
    # with the low-rank component gives a single sum of convolutions.
    total = inverse((fft(A) * fft(B)).sum(axis=0))
    q = N * abs(t)**2 + 2 * (t.conj() * total).real
    # Pairwise products give the low-rank squared norm. Only one triangle
    # is needed. Accumulate in Fourier space before the final inverse FFT.
    acc = np.zeros(N, complex)
    for i in range(len(A)):
        f = fft(A[:i+1] * A[i].conj()) * fft(B[:i+1] * B[i].conj())
        acc += 2 * f.sum(axis=0) - f[-1]
    q += inverse(acc).real
    if q.min() < -1e-9 or not abs(q.sum() - 1) < 1e-9:
        raise ArithmeticError("Convolution result does not normalize.")
    q = np.maximum(q, 0)
    return q / q.sum()


def _test():
    rng = np.random.default_rng(743841)
    errors = []
    for g in (Grid(1, 3), Grid(2, 2), Grid(3, 2), Grid(4, 2)):
        shape = (g.B,) * g.d
        labels = np.indices(shape).reshape(g.d, -1)
        folds = np.ravel_multi_index(
            (labels[:, :, None] + labels[:, None, :]) % g.B, shape).ravel()
        F = np.fft.fftn(np.eye(g.M).reshape(shape + (g.M,)),
                        axes=tuple(range(g.d)), norm='ortho').reshape(g.M, g.M)
        e = np.eye(g.M)[0]
        for s in (rng.normal(size=g.M), rng.random(g.M),
                  -rng.random(g.M), np.roll(e, 1), -e):
            s = s / np.linalg.norm(s)
            d = s + (1 if s[0] >= 0 else -1) * e
            J = np.eye(g.M) - 2 * np.outer(d, d) / (d @ d)
            for mode in ('base', 'AB', 'BA', 'weak', 'repeat'):
                M = overlap.direct(F.conj().T @ s, overlap.sequence(mode, g.m))
                W = F @ M @ F.T
                for route in (False, True):
                    T = W @ J if route else W
                    ref = np.bincount(folds, weights=abs(T.ravel())**2, minlength=g.M)
                    q = law(g, s, mode, route)
                    if mode == 'base' and route:
                        assert max(abs(q - s*s)) < 5e-12
                    errors.append(max(abs(q - ref)))
    print(len(errors), 'joint folded distributions checked, maximum error', max(errors))
    assert max(errors) < 5e-12


if __name__ == '__main__':
    _test()
