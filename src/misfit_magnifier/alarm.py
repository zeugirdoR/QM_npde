"""Is the fit right? Copies needed for 90% detection at 5% false alarms, on q qubits.
Truth: sqrt(f) = cos(t) sqrt(f0) + sin(t) e, e a random direction, 1 - overlap^2 = sin(t)^2 = eps. f0 uniform after the map T.
Ordinary: n samples, the collision test (sum over pairs of equal outcomes) and Pearson's test; the better one is kept.
Undo:     undo the fit, alarm if any run fails; with background b, alarm if failures exceed the 95% point of Binomial(n, b)."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(5)
def truth(D, eps):
    r = np.ones(D) / np.sqrt(D); e = rng.standard_normal(D); e -= r * (r @ e); e /= np.linalg.norm(e)
    return (np.sqrt(1 - eps) * r + np.sqrt(eps) * e) ** 2
def power_classical(D, n, eps, R=1500):
    T = lambda C: ((C * (C - 1.)).sum(1))                  # equal to Pearson's statistic up to constants for uniform f0
    c0 = np.quantile(T(rng.multinomial(n, np.ones(D) / D, R)), .95)
    return np.mean([T(rng.multinomial(n, truth(D, eps), 50)).__gt__(c0).mean() for _ in range(R // 50)])
def need(pw, lo=1):
    hi = lo
    while pw(hi) < .9: hi *= 2
    lo = hi // 2
    while hi - lo > max(1, hi // 40):
        k = (lo + hi) // 2
        if pw(k) < .9: lo = k
        else: hi = k
    return hi
def undo(eps, b):
    p = 1 - (1 - eps) * (1 - b)
    def pw(n): c = stats.binom.ppf(.95, n, b) if b else 0; return stats.binom.sf(c, n, p)
    n = need(pw)
    return n
eps = .02
print('misfit eps = %.2f (H2 = %.4f). Copies needed:' % (eps, 1 - np.sqrt(1 - eps)))
print('qubits  outcomes  ordinary  1.03 sqrt(D)/eps |  undo, no noise   b=2%   b=10%   b=30%   | ratio, no noise')
for q in (2, 4, 6, 8, 10, 12):
    D = 2 ** q; c = need(lambda n: power_classical(D, n, eps), 8); u = [undo(eps, b) for b in (0, .02, .1, .3)]
    print('%4d %9d %9d %12.0f      | %8d %11d %7d %7d   | %.1f' % (q, D, c, 1.03 * np.sqrt(D - 1) / eps, *u, c / u[0]))
