"""Numerical checks of studies/squared_kernel_theorem.pdf. NumPy only, a few seconds. phi is the standard normal density, s = e^{i theta}."""
import numpy as np
from math import factorial, log, sqrt, pi
ok = tot = 0
def chk(name, good, info=""):
    global ok, tot; tot += 1; ok += bool(good); print(f" [{'PASS' if good else 'FAIL'}] {name}  {info}")
c = np.cos; x = np.linspace(-11, 11, 1101); dx = x[1] - x[0]; phi = np.exp(-x * x / 2) / sqrt(2 * pi); w = phi * dx; X, Y = x[:, None], x[None]
A = lambda t: 2 * c(t / 2) / np.sqrt(2 * c(t))
B = lambda t: (1 + np.exp(-1j * t)) * np.sqrt((1 + np.exp(1j * t)) / (3 + np.exp(1j * t)))
M = lambda t: 2 * (1 + c(t)) / np.sqrt((1 + 2 * c(t)) * (3 + 2 * c(t)))
C = lambda t: .5 * (.5 * A(t) + .5 * B(t).real - M(t)); kap = lambda t: 1 / (8 * c(t / 2) ** 2)
Ct = lambda t: C(t) + kap(t) * c(t) / (2 * c(t / 2) ** 2) + 2 * kap(t) ** 2
def infl(t, plug):
    s = np.exp(1j * t); u = (np.sqrt((1 + s) / s) * np.exp(-X ** 2 / (2 * s * (1 + s)) + X * Y / s - Y ** 2 / (2 * s))).real; u = u - w @ u
    return u + kap(t) * (X ** 2 - 1) * (Y ** 2 - 1) if plug else u
def limit(s): z = np.exp(-(X - Y) ** 2 / (2 * s)) @ w; p = abs(z) ** 2; return p / (p.sum() * dx)
chk("Lemma 1: the squared kernel reproduces N(0,1) for |s| = 1, at any phase", max(abs(limit(np.exp(1j * t)) - phi).max() for t in (0, .5, 1, 1.4)) < 1e-12)
chk("Lemma 1: and not for |s| = 0.7 or 1.4", min(abs(limit(r * np.exp(.5j)) - phi).max() for r in (.7, 1.4)) > .02)
th = (0, .4, .8, 1.1)
chk("Theorem 3: C(theta) against quadrature", max(abs(C(t) - .5 * w @ infl(t, 0) ** 2 @ w) for t in th) < 1e-9, f"C(0) = {C(0):.5f} = (sqrt 2 - 4/sqrt 15)/2")
chk("Theorem 3: with the variance estimated, against quadrature", max(abs(Ct(t) - .5 * w @ infl(t, 1) ** 2 @ w) for t in th) < 1e-9, f"{Ct(0):.5f}")
T = np.linspace(0, 1.5, 3001); i, j = C(T).argmin(), Ct(T).argmin()
chk("Theorem 3: a complex phase lowers both constants", C(T[i]) < C(0) and Ct(T[j]) < Ct(0), f"known variance {C(T[i]):.4f} at {T[i]:.2f} ({100*(1-C(T[i])/C(0)):.1f}% lower); estimated {Ct(T[j]):.4f} at {T[j]:.2f} ({100*(1-Ct(T[j])/Ct(0)):.1f}% lower)")
chk("Fitted Gaussian constant 1/4 is below every phase", Ct(T).min() > .25)
H3, H4 = (x ** 3 - 3 * x) / sqrt(6), (x ** 4 - 6 * x * x + 3) / sqrt(24)
def bias(g, t=0): return float(w @ (g / 2 - infl(t, 0) @ (w * g)) ** 2)
chk("Theorem 4: squared bias in the skew and kurtosis directions, real kernel", abs(bias(H3) - 63 / 384) < 1e-9 and abs(bias(H4) - 13 / 64) < 1e-9, f"{bias(H3):.4f}, {bias(H4):.4f} against 1/4; at theta = .8: {bias(H3,.8):.4f}, {bias(H4,.8):.4f}")
lim = lambda b2, g: Ct(0) + b2 / 2 * bias(g)
chk("Theorem 4: the squared kernel loses to the fitted Gaussian at beta^2 = .7 and wins at .9 (skew)", lim(.7, H3) > .25 + .7 / 8 and lim(.9, H3) < .25 + .9 / 8, f"beta^2 > {(Ct(0)-.25)/(.125-bias(H3)/2):.3f} (skew), {(Ct(0)-.25)/(.125-bias(H4)/2):.3f} (kurtosis)")
t = np.linspace(0, 40, 400001); dt = t[1] - t[0]
def best_linear(n): q = np.exp(-t * t); return ((q * (1 - q) / (1 + (n - 1) * q)).sum() * dt) / pi
ns = [10, 10 ** 2, 10 ** 3, 10 ** 4, 10 ** 6, 10 ** 9]
chk("Theorem 2a: best linear risk above (sqrt(log n) - sqrt(pi)/2)/(2 pi n)", all(best_linear(n) > (sqrt(log(n)) - sqrt(pi) / 2) / (2 * pi * n) for n in ns), "n x risk: " + ", ".join(f"{n*best_linear(n):.3f}" for n in ns))
D = lambda t: 4 * (phi * w) @ infl(t, 1) ** 2 @ w
chk("Same metric: n x MISE of the squared kernel tends to a constant, which every linear kernel exceeds for n >= 31", all(n * best_linear(int(n)) > D(0) for n in np.logspace(1.5, 12, 60).astype(int)), f"{D(0):.4f} (real), {D(.7):.4f} (theta .7); best linear reaches that at n = {next((n for n in np.unique(np.logspace(.5, 12, 400).astype(int)) if n*best_linear(int(n)) > D(0)), None)}")
r = np.random.default_rng(0); good = True
for _ in range(300):
    k = r.integers(1, 6); m, v, p = r.normal(0, 2, k), r.uniform(0, 2, k), r.dirichlet(np.ones(k)); cf = lambda z: (p * np.exp(-v * z[:, None] ** 2 / 2) * np.cos(m * z[:, None])).sum(1); z = np.linspace(0, 6, 400); good &= np.all(1 - cf(2 * z) <= 4 * (1 - cf(z)) + 1e-12)
chk("Theorem 2b: 1 - Re K(2t) <= 4(1 - Re K(t)) on 300 random mixtures", good)
gam2 = A(0); worst = 0; nrm = lambda q: sqrt((abs(q) ** 2).sum() * dx)
for _ in range(200):
    e = r.uniform(0, .5); f = (1 - e) * phi + e * np.exp(-(x - r.normal(0, 1.5)) ** 2 / (2 * (u := r.uniform(.2, 2)))) / sqrt(2 * pi * u); d = nrm(np.sqrt(f) - np.sqrt(phi)); K = np.exp(-(X - Y) ** 2 / 2); z = K @ (f * dx); worst = max(worst, nrm(z / nrm(z) - np.sqrt(f)) / ((1 + 4 * sqrt(gam2)) * d))
chk("Theorem 1: limit error at most (1 + 4 gamma) Delta, 200 random densities", worst <= 1, f"largest ratio {worst:.3f}")
G = np.random.default_rng(1).normal(size=(4000, 40)); E = []
for S in G: z = np.exp(-(x[:, None] - S[None]) ** 2 / 2).sum(1); E.append(nrm(z / nrm(z) - np.sqrt(phi)) ** 2)
chk("Theorem 1: at the Gaussian, n = 40, error below 4(gamma^2 - 1)/n", np.mean(E) < 4 * (gam2 - 1) / 40, f"{np.mean(E):.5f} against {4*(gam2-1)/40:.5f}; first-order value 2C(0)/n = {2*C(0)/40:.5f}")
print(f"{ok}/{tot} checks passed")
