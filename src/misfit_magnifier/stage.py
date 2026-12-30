"""Refit and magnify: error against number of uses of the source, for the same model and the same estimator.
usage: stage.py REPS WORKERS"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, concurrent.futures as cf
from core import *
X = grid(6); W = hadamard(6)
def draw(rng, n, v): p = v ** 2; return rng.multinomial(n, p / p.sum()).astype(float)
def fit_normal(c):
    n = c.sum(); mu = c @ X / n; return mu, np.sqrt(c @ X ** 2 / n - mu ** 2)
def plain(psi, N, K, rng):
    c = draw(rng, N, psi); mu, s = fit_normal(c); B = basis(X, K, mu, s); e0 = np.eye(K + 1)[0]
    a = mle([(c, B, e0, 1)], e0); return H2((B @ a) ** 2, psi ** 2), H2(B[:, 0] ** 2, psi ** 2)
def loglik(st, a):
    L = 0.
    for c, B, r, m in st:
        U, al, _, _ = CH(m, a @ r); p = B @ (al * r + U * a); I = c > 0; L += c[I] @ np.log(p[I] ** 2 + 1e-9)
    return L
def refit(st, a, rng, extra=0):
    """Best likelihood over several starts: the last estimate, a linear step read off the flat wave in the last stage,
    and `extra` random starts at the distance that the test runs suggest."""
    c, B, r, m = st[-1]; starts = [a] + [unit(a + rng.standard_normal(len(a)) * .5 / m / np.sqrt(len(a))) for _ in range(extra)]
    if m > 1:
        I = c > 0; d = B[I].T @ (c[I] / (B[I] @ r)) / (2 * c.sum()); starts.append(unit(r + (d - r * (r @ d)) / m))
    return max((mle(st, v, eps=(1e-4, 1e-6)) for v in starts), key=lambda v: loglik(st, v))
def staged(psi, N, K, rng, first=300, runs=25, T=24, lo=.06, hi=.17, mmax=10 ** 9):
    """Stage 0: ordinary samples. Then repeat: take the last estimate as the reference; test runs (magnify m times, undo
    the reference, look for anything but zero) set m so that between `lo` and `hi` of them fail; measurement runs (magnify,
    undo, Hadamard on every qubit) feed a refit on all the data. Every use of the source or its inverse is counted."""
    c = draw(rng, first, psi); mu, s = fit_normal(c); B = basis(X, K, mu, s); e0 = np.eye(K + 1)[0]
    st = [(c, B, e0, 1)]; a = mle(st, e0); used = first; ms = [1]; m = 3; done = False
    while not done:
        r = B @ a; th = np.arccos(np.clip(abs(psi @ r), 0, 1)); down = False; tried = len(st) == 1
        while True:
            if used + T * m > N: done = True; break
            f = rng.binomial(T, np.sin(m * th) ** 2) / T; used += T * m
            if f > .08 and m == ms[-1] and not tried:              # the refit should have passed: look for a better one
                tried = True; b = refit(st, a, rng, 12)
                if loglik(st, b) > loglik(st, a) + .5: a = b; r = B @ a; th = np.arccos(np.clip(abs(psi @ r), 0, 1)); continue
            if f > hi and m > 1: m = max(1, (m // 2) | 1); down = True; continue
            nxt = min(mmax, 2 * m + 1)
            if f >= lo or down or nxt == m or used + (T + runs * K) * nxt > N: break
            m = nxt
        if done: break
        n = runs * K
        if used + (2 * n + T) * m > N or len(ms) > 14: n = (N - used) // m; done = True
        if n < 1: break
        A = W @ undo(r); c = draw(rng, n, A @ magnify(psi, r, m)); used += n * m; ms.append(m)
        st.append((c, A @ B, a, m)); a = refit(st, a, rng, 2)
    if ms[-1] > 1: a = refit(st, a, rng, 12)
    return H2((B @ a) ** 2, psi ** 2), used, ms
def job(t):
    nm, N, K, seed = t; rng = np.random.default_rng([seed, N, K]); psi = amp(TRUTHS[nm], X)
    p, f = plain(psi, N, K, rng); q, u, ms = staged(psi, N, K, rng); return t, p, f, q, u, ms
if __name__ == '__main__':
    R, Wk = int(sys.argv[1]), int(sys.argv[2]); NS = (3000, 30000, 100000); KS = (6, 10, 16, 22)
    jobs = [(nm, N, K, s) for nm in TRUTHS for N in NS for K in KS for s in range(R)]
    with cf.ProcessPoolExecutor(Wk) as ex: res = list(ex.map(job, jobs, chunksize=4))
    print('Mean H2 times 1e5 (median), same number of uses of the source, best degree for each method in hindsight.')
    for nm in TRUTHS:
        print(nm)
        for N in NS:
            t = {}
            for K in KS:
                r = [x for x in res if x[0][:3] == (nm, N, K)]; P, Q = np.array([x[1] for x in r]), np.array([x[3] for x in r])
                t[K] = (P.mean(), np.median(P), Q.mean(), np.median(Q), np.mean([x[2] for x in r]), max(x[4] for x in r), r[0][5], P.std() / R ** .5, Q.std() / R ** .5)
            kp, kq = min(KS, key=lambda k: t[k][0]), min(KS, key=lambda k: t[k][2])
            print('  uses %6d  plain fit %7.2f | ordinary samples %7.2f+-%.2f (%.2f) deg %d | magnified %7.2f+-%.2f (%.2f) deg %d used<=%d m=%s | ratio %.1f' % (N, 1e5 * t[kp][4], 1e5 * t[kp][0], 1e5 * t[kp][7], 1e5 * t[kp][1], kp, 1e5 * t[kq][2], 1e5 * t[kq][8], 1e5 * t[kq][3], kq, t[kq][5], t[kq][6], t[kp][0] / t[kq][2]))
