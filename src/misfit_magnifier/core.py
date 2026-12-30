"""Misfit magnifier: exact laws on a grid register, maximum likelihood on real amplitudes."""
import numpy as np
from numpy.polynomial import hermite_e as He
from scipy import stats
from scipy.optimize import minimize

def grid(q=6, w=5.0): return np.linspace(-w, w, 2 ** q)
def unit(v): return v / np.linalg.norm(v)
def amp(pdf, x): return unit(np.sqrt(pdf(x)))
def normal_ref(x, mu=0., s=1.): return amp(lambda t: np.exp(-(t - mu) ** 2 / (2 * s * s)), x)
def basis(x, K, mu=0., s=1.):
    """Orthonormal functions: normal amplitude times polynomials up to degree K."""
    r = normal_ref(x, mu, s); z = (x - mu) / s
    Q, _ = np.linalg.qr(np.stack([r * He.hermeval(z, np.eye(K + 1)[k]) for k in range(K + 1)], 1))
    return Q * np.where((Q.T @ r)[:1] < 0, -1, 1)
def magnify(psi, ref, m):
    """State after (m-1)/2 rounds of [reflect about ref, reflect about psi]: the angle to ref becomes m times larger."""
    c = np.clip(psi @ ref, -1, 1); th = np.arccos(c)
    if th < 1e-14: return ref.copy()
    e = (psi - c * ref) / np.sin(th)
    return np.cos(m * th) * ref + np.sin(m * th) * e
def magnify_circuit(psi, ref, m):
    v = psi.copy()
    for _ in range((m - 1) // 2):
        v = 2 * ref * (ref @ v) - v
        v = 2 * psi * (psi @ v) - v
    return v
def H2(p, q): return 1 - np.sum(np.sqrt(p * q))

def cheb(m, c):
    """U_{m-1}(c) and its derivative, from sin(m t)/sin t, with a series near c = 1."""
    if m == 0: return 0., 0.
    c = min(max(c, -1.), 1.); t = np.arccos(c)
    if m * t < 1e-2:
        k = m * m - 1; return m * (1 - k * t * t / 6), m * k / 3 * (1 - (m * m - 4) * t * t / 10)
    s = np.sin(t); U = np.sin(m * t) / s; return U, (c * U - m * np.cos(m * t)) / s ** 2
def CH(m, c):
    U, dU = cheb(m, c); W, dW = cheb(m - 1, c); return U, -W, dU, -dW

def mle(stages, a0, eps=(1e-3, 1e-5, 1e-7)):
    """Real unit vector a maximizing the joint likelihood. stages: (counts, readout matrix, ref in basis coordinates, m).
    log(p^2 + eps) with eps -> 0 lets the search pass sign changes in the tails."""
    idx = [np.nonzero(s[0])[0] for s in stages]
    n = sum(s[0].sum() for s in stages)
    def f(v, ep):
        nv = np.linalg.norm(v); a = v / nv; L = 0.; g = np.zeros_like(a)
        for (cnt, B, r, m), I in zip(stages, idx):
            C = B[I]; w = cnt[I]
            if m == 1:
                p = C @ a; q = p * p + ep; L -= w @ np.log(q); g -= C.T @ (2 * w * p / q); continue
            c = a @ r; U, al, dU, dal = CH(m, c)
            Cr, Ca = C @ r, C @ a; p = al * Cr + U * Ca; q = p * p + ep
            L -= w @ np.log(q); z = 2 * w * p / q
            g -= U * (C.T @ z) + r * 0 + a * 0 + r * (dal * (z @ Cr) + dU * (z @ Ca))
        return L / n, (g - a * (a @ g)) / nv / n
    v = a0
    for ep in eps: v = unit(minimize(f, v, args=(ep,), jac=True, method='BFGS', options=dict(maxiter=300, gtol=1e-6)).x)
    return v if v[0] > 0 else -v

def hadamard(q):
    W = np.ones((1, 1))
    for _ in range(q): W = np.block([[W, W], [W, -W]]) / np.sqrt(2)
    return W
def undo(ref):
    """A real reflection V with V|0> = ref, so that V undoes the fit."""
    v = -ref.copy(); v[0] += 1; n = v @ v
    return np.eye(len(ref)) - (2 / n * np.outer(v, v) if n > 1e-20 else 0)

TRUTHS = {
 'gamma 16 (skewed)': stats.gamma(16, loc=-4, scale=.25).pdf,
 'logistic (heavy tails)': stats.logistic(scale=np.sqrt(3) / np.pi).pdf,
 'normal mixture': lambda x: .8 * stats.norm(-.25, .85).pdf(x) + .2 * stats.norm(1., 1.1).pdf(x),
}
