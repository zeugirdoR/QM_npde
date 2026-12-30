"""Calibrating the misfit magnifier without switching the misfit off.

With randomized gates the magnified frequencies are close to 1/8 + F (ideal - 1/8) + a small offset. The calibration of hardware2.py
needed a source with its misfit switched off. Three replacements were tried. The first one is the design to use.
  bare  the same circuit on the same source, without the last Hadamards. The fit state then gives 000, and the share of 000 is
        P0 = F cos^2(3 theta) + (1 - F)/8. The flat runs give theta once F is known, so the two together fix both.
        These runs use the source and are counted: a tenth of the budget.
  self  the fit compared with itself: V takes the place of U. The misfit is zero, so what is seen is the offset of the parts that
        both circuits share, the two reflections about 000. These runs do not use the source. Subtracting it adds more noise than it
        removes, so it is only useful as a warning when it is far from flat.
  echo  the source run forwards and backwards in the same circuit. It returns to 000 for every source, and the share of 000 is F.
Rule for use: m theta below about 0.35, so theta below 0.12 at m = 3. Beyond that the flat wave changes sign and the square root
fails. The bare runs show it: P0/F falls below 0.88. Then use a smaller m, move the fit, and magnify again.

  python selfcal.py circuits          compile the circuits once (Qiskit), saved in results/circuits3.json
  python selfcal.py test SEED N SIZE  N random sources, each on a random chip, with misfits scaled by SIZE (NumPy only)
  python selfcal.py attempt SEED N X  N simulated hardware tests: 4 random sources, 4 repeats each, plus a fixed error of squared size X
"""
import json, pathlib, sys
import numpy as np
from hardware import FLAT, W, angle, estimate
from rehearse2 import CZ, DEP, I2, P, SX, X, Z, on, rot, sup
FILE = pathlib.Path(__file__).with_name("results") / "circuits3.json"; FIT = [.9, 1.3, 1.1]; USES = 30000; LIMIT = 7 / (4 * USES)


def build(kind):
    """One circuit for any source of the family, with the 3 shifts and 2 links as parameters. The last character of kind is m."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from circ import fit, flip0
    t = ParameterVector("t", 5); U = QuantumCircuit(3); V = fit(); c = QuantumCircuit(3)
    for i in range(3): U.ry(FIT[i] + t[i], i)
    for i in range(2): U.cx(i, i + 1); U.ry(t[3 + i], i); U.cx(i, i + 1)
    Ud, Vd = U.inverse(), V.inverse(); add = lambda *g: [flip0(c) if x == "S" else c.compose(x, inplace=True) for x in g]
    if kind[:4] == "self":
        for g in (V, Vd, "S", V, Vd, "S", V, Vd): add(g); c.barrier()
    elif kind[:4] == "echo":                                       # forwards and backwards: returns to 000 for every source
        for g in (U, Ud, "S", V, Vd, "S", U, Ud): add(g); c.barrier()
    else: add(U, *(() if kind[-1] == "1" else (Vd, "S", V, Ud, "S", U)), Vd)
    if kind[:4] in ("flat", "self"): c.h(range(3))
    c.measure_all(); return c


def compiled(backend, line, kind):
    """The compilation with the smallest expected error on this line of three qubits."""
    import itertools
    from qiskit import transpile
    from hardware2 import cost
    c = build(kind); return min((transpile(c, backend, optimization_level=3, seed_transpiler=s, initial_layout=list(p)) for p in itertools.permutations(line) for s in range(3)), key=lambda x: cost(x, backend))


def templates():
    """Compiled circuits as lists of (gate, qubits, angle), with the angle as c0 + c . (3 shifts, 2 links). Saved, so that the rest needs NumPy only."""
    if FILE.exists(): return json.loads(FILE.read_text())
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from hardware2 import lines
    be = FakeKingston(); line = lines(be)[0]; out = {}
    for kind in ("flat3", "bare3", "self3", "echo3", "flat1"):
        b = compiled(be, line, kind); ix = lambda x: b.find_bit(x).index; meas = {ix(g.qubits[0]): ix(g.clbits[0]) for g in b.data if g.operation.name == "measure"}
        val = [[float(g.operation.params[0]) if g.operation.params else 0. for g in (b.assign_parameters(list(x)) if b.parameters else b).data] for x in np.vstack([np.zeros(5), np.eye(5)])]
        out[kind] = [(g.operation.name, [meas[ix(q)] for q in g.qubits], [val[0][i]] + [val[j + 1][i] - val[0][i] for j in range(5)]) for i, g in enumerate(b.data) if g.operation.name not in ("measure", "barrier")]
    FILE.write_text(json.dumps(out)); return out


def truth(t):
    """Exact misfit amplitudes of the source with parameters t."""
    ry = lambda x: np.array([[np.cos(x / 2), -np.sin(x / 2)], [np.sin(x / 2), np.cos(x / 2)]]); v = np.eye(8)[0]; cx = lambda v, a, b: v[[i ^ ((i >> a & 1) << b) for i in range(8)]]
    for q in range(3): v = np.real(on({q: ry(FIT[q] + t[q])})) @ v
    for q in range(2): v = cx(np.real(on({q: ry(t[3 + q])})) @ cx(v, q, q + 1), q, q + 1)
    for q in range(3): v = np.real(on({q: ry(-FIT[q])})) @ v
    return v[1:] * np.sign(v[0])


def chip(model, rng):
    """A random chip. Fixed errors: every CZ exp(-i(a ZZ + b Z1 + c Z2)), every sx an over-rotation and a phase. Random errors: `even`
    is depolarizing, `uneven` a random mix of the 15 Pauli errors with decay of all three qubits. sd: size of the fixed errors."""
    C = {}
    for k in CZ:
        a, b = k; M = CZ[k]
        for A in (on({a: Z, b: Z}), on({a: Z}), on({b: Z})): M = rot(A, rng.normal(0, .012 if model != "none" else 0)) @ M
        M = sup(M)
        if model == "even": M = (1 - .0035) * M + .0035 * DEP[k] @ M
        if model == "uneven":
            w = rng.dirichlet(.3 * np.ones(15)) * .0035; M = (1 - .0035) * M + sum(w[i - 1] * sup(on({a: P[i // 4], b: P[i % 4]})) for i in range(1, 16)) @ M
            for q in range(3): g = 4e-4 * rng.uniform(.5, 2); M = (sup(on({q: np.diag([1, (1 - g) ** .5]).astype(complex)})) + sup(on({q: np.array([[0, g ** .5], [0, 0]], complex)}))) @ M
        C[k] = M
    s = 0. if model == "none" else .003; return C, [rot(Z, rng.normal(0, s)) @ rot(X, rng.normal(0, s)) @ SX for _ in range(3)], (0. if model == "none" else .005)


def rz(x): o = np.zeros(np.shape(x) + (2, 2), complex); o[..., 0, 0] = np.exp(-.5j * x); o[..., 1, 1] = np.exp(.5j * x); return o


def law(prog, t, c, rng, n=600, randomize=True):
    """Outcome law of each of n random versions of a circuit. The random Paulis around every CZ are merged into the neighbouring
    one-qubit gates, and each of these is played as rz sx rz sx rz, as on the machine."""
    C, sx, ro = c; r = np.zeros((n,) + (2,) * 6, complex); r[(slice(None),) + (0,) * 6] = 1; t = np.r_[1., t]; G = [np.broadcast_to(I2, (n, 2, 2)).copy() for _ in range(3)]
    PX = np.array([I2, X]); PZ = np.array([I2, Z])
    def play(q):
        nonlocal r
        g = G[q]; g = g / np.sqrt(np.linalg.det(g))[:, None, None]; th = 2 * np.arctan2(abs(g[:, 1, 0]), abs(g[:, 0, 0])); u = 2 * np.angle(g[:, 1, 1]); v = 2 * np.angle(g[:, 1, 0]); u = np.where(abs(g[:, 1, 1]) < 1e-9, v, u); v = np.where(abs(g[:, 1, 0]) < 1e-9, u, v)
        U = rz((u + v) / 2 + np.pi) @ sx[q] @ rz(th + np.pi) @ sx[q] @ rz((u - v) / 2); a = 2 - q; i = "abcdef"; o = i.replace(i[a], "x").replace(i[a + 3], "y")
        r = np.einsum(f"nx{i[a]},n{i},ny{i[a + 3]}->n{o}", U, r, U.conj(), optimize=["einsum_path", (0, 1), (0, 1)]); G[q] = np.broadcast_to(I2, (n, 2, 2)).copy()
    for g, q, k in prog:
        if g == "rz": G[q[0]] = rz(np.dot(k, t)) @ G[q[0]]
        elif g in ("sx", "x"): G[q[0]] = (SX if g == "sx" else X) @ G[q[0]]
        else:
            a, b = q; xa, za, xb, zb = rng.integers(0, 2, (4, n)) if randomize else np.zeros((4, n), int)
            G[a] = PX[xa] @ PZ[za] @ G[a]; G[b] = PX[xb] @ PZ[zb] @ G[b]; play(a); play(b); r = (r.reshape(n, 64) @ C[tuple(sorted(q))].T).reshape((n,) + (2,) * 6); G[a] = PX[xa] @ PZ[za ^ xb]; G[b] = PX[xb] @ PZ[zb ^ xa]
    f = rng.integers(0, 2, (3, n)) if randomize else np.zeros((3, n), int)
    for q in range(3): G[q] = PX[f[q]] @ G[q]; play(q)
    p = np.real(r.reshape(n, 64)[:, ::9]); i = np.arange(8)[None] ^ (f[0] + 2 * f[1] + 4 * f[2])[:, None]; p = np.take_along_axis(p, i, 1)
    for q in range(3): p = (1 - ro) * p + ro * p[:, [i ^ (1 << q) for i in range(8)]]
    return p / p.sum(1, keepdims=True)


def contrast(flat, P0, m=3, back=1 / 8):
    """Solve P0 = F cos^2(m theta) + (1 - F) back together with the flat runs."""
    F = P0
    for _ in range(30): c = np.cos(angle(flat, FLAT, F)[0]) ** 2; F = np.clip((P0 - back) / (c - back), .3, 1.)
    return F


NAMES = ("no calibration", "misfit off, frequencies and F", "misfit off, only F", "echo, only F", "bare", "bare and self", "plain sampling")


def scores(T, t, model, rng, share=.1, R=60):
    """Mean score of each way to calibrate over R repeats of 30,000 uses, then: F of the signal, F from bare runs, echo, misfit off;
    offset left after bare runs, after bare and self runs; the same with ordinary gates; size of the misfit."""
    d = truth(t); c = chip(model, rng); L = {k: law(T[k], t, c, rng) for k in T}; z = {k: law(T[k], np.zeros(5), c, rng).mean(0) for k in ("flat3", "bare3")}; n = USES // 3; k = int(share * n); o = []
    def draw(p, n): p = p[rng.integers(0, len(p), 100)].mean(0) if p.ndim == 2 else p; return rng.multinomial(n, p) / n
    e = lambda x: np.sum((x - d) ** 2); less = lambda p, s: np.maximum(p - s + 1 / 8, 1e-4)
    for _ in range(R):
        f, own, own0 = draw(L["flat3"], n - k), draw(L["bare3"], k)[0], draw(L["self3"].mean(0), 60000); full = draw(L["flat3"], n); ne = int(n * share * 3 / 4); f2, ec = draw(L["flat3"], n - ne * 4 // 3), draw(L["echo3"], ne)[0]
        c0, F0 = draw(z["flat3"], 60000), draw(z["bare3"], 10000)[0]; g = less(f, own0)
        o.append([e(estimate(full, FLAT, 1., 3)), e(estimate(full, c0, F0, 3)), e(estimate(full, FLAT, F0, 3)), e(estimate(f2, FLAT, ec, 3)), e(estimate(f, FLAT, contrast(f, own), 3)), e(estimate(g, FLAT, contrast(g, own), 3)), e(estimate(draw(L["flat1"], USES), FLAT, 1., 1))])
    y, b = L["flat3"].mean(0), L["bare3"].mean(0)[0]; x = 8 * law(T["flat3"], t, chip("none", rng), rng, 1)[0] - 1; g = less(y, L["self3"].mean(0)); y0, b0, s0 = (law(T[k], t, c, rng, 1, False)[0] for k in ("flat3", "bare3", "self3")); g0 = less(y0, s0); left = lambda y, b: e(estimate(y, FLAT, contrast(y, b), 3))
    return np.r_[np.mean(o, 0), x @ (8 * y - 1) / (x @ x), contrast(y, b), L["echo3"].mean(0)[0], z["bare3"][0], left(y, b), left(g, b), left(y0, b0[0]), left(g0, b0[0]), np.linalg.norm(d)]


def source(rng, size=1.): return size * np.r_[rng.uniform(-.04, .04, 3), rng.uniform(-.15, .15, 2)]


def main():
    a = sys.argv[1]; T = templates(); rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    if a == "circuits":
        print({k: sum(g[0] == "cz" for g in v) for k, v in T.items()}); t = source(rng); d = truth(t); c = chip("none", rng); p, b, s, e = (law(T[k], t, c, rng, 5) for k in ("flat3", "bare3", "self3", "echo3"))
        print("no noise, five random versions: estimate against the truth %.1e, contrast %.9f, self away from flat %.1e, echo returns %.9f" % (max(np.abs(estimate(x, FLAT, 1., 3) - d).max() for x in p), contrast(p[0], b[0, 0]), np.abs(s - 1 / 8).max(), e[:, 0].min()))
    elif a == "attempt":
        for i in range(int(sys.argv[3])):
            s, c, x = [], chip(("even", "uneven")[i % 2], rng), float(sys.argv[4])
            for _ in range(4):
                t = source(rng)
                while np.arcsin(np.linalg.norm(truth(t))) > .115: t = source(rng)
                d = truth(t); L = [law(T[k], t, c, rng, 400) for k in ("flat3", "bare3")]; u = rng.standard_normal(7); u *= x ** .5 / np.linalg.norm(u)
                for j in range(4): f, b = (rng.multinomial(n, l[100 * j:100 * j + 100].mean(0)) / n for l, n in zip(L, (9000, 1000))); s.append(np.sum((estimate(f, FLAT, contrast(f, b[0]), 3) + u - d) ** 2))
            s = np.array(s); print("%.4g %.4g" % (s.mean(), s.mean() + 1.753 * s.std(ddof=1) / 4), flush=True)
    else:
        for model in ("even", "uneven"):
            for _ in range(int(sys.argv[3])): print(model, sys.argv[4], " ".join("%.5g" % x for x in scores(T, source(rng, float(sys.argv[4])), model, rng)), flush=True)


if __name__ == "__main__": main()
