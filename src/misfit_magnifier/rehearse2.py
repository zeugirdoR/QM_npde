"""Rehearsal of the second attempt, without a quantum computer. Exact density matrices on three qubits.
Error of each CZ: a fixed unitary exp(-i(a ZZ + b1 Z1 + b2 Z2)) that depends on the pair of qubits, then random (depolarizing) noise.
Error of each sx: a fixed over-rotation that depends on the qubit. Randomizing the gates turns the signs of a, b1, b2 at random
from one version of the circuit to the next. It does not touch the sx errors.

  python rehearse2.py bias SEED SIZES      systematic error left after calibration, with and without randomized gates
  python rehearse2.py pass SEED SIZE N     N simulated attempts with 50 random versions per circuit: how often the criteria hold
The random error per CZ is the environment variable DEP, 0.0055 by default. results/rehearse2.txt has the record.
"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.dont_write_bytecode = True
import json, os, pathlib
import numpy as np
from hardware import W, target, estimate, LIMIT
I2, X, Y, Z = np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)
P = [I2, X, Y, Z]
def on(ops):                                     # {qubit: 2x2}; qubit 0 is the last factor
    m = np.eye(1)
    for q in (2, 1, 0): m = np.kron(m, ops.get(q, I2))
    return m
def rot(A, t): return np.cos(t) * np.eye(len(A)) - 1j * np.sin(t) * A
CIRCUITS = pathlib.Path(__file__).with_name("results") / "circuits2.json"
def program():
    """The six compiled circuits as lists of (gate, qubits, angle), on one line of three qubits of FakeKingston. Saved, so that the rest needs NumPy only."""
    if CIRCUITS.exists(): return json.loads(CIRCUITS.read_text())
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from hardware2 import compiled, lines
    be = FakeKingston(); line = lines(be)[0]; out = {}
    for m in (1, 3):
        for kind, flat, z in (("source", True, 1.), ("null", True, 0.), ("zero", False, 0.)):
            b = compiled(be, line, m, flat).assign_parameters([z]); ix = lambda x: b.find_bit(x).index
            meas = {ix(g.qubits[0]): ix(g.clbits[0]) for g in b.data if g.operation.name == "measure"}
            out[f"{kind}{m}"] = [(g.operation.name, [meas[ix(q)] for q in g.qubits], float(g.operation.params[0]) if g.operation.params else 0.) for g in b.data if g.operation.name not in ("measure", "barrier")]
    CIRCUITS.write_text(json.dumps(out)); return out
SX = (np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2)
def sup(U): return np.kron(U, U.conj())             # acts on r.reshape(64)
DEP = {(a, b): sum(sup(on({a: p, b: s})) for p in P for s in P) / 16 for a, b in ((0, 1), (1, 2), (0, 2))}
CZ = {(a, b): np.diag([1. if not (i >> a & 1 and i >> b & 1) else -1. for i in range(8)]) for a, b in DEP}
def run(prog, err, dep, twirl, ro):
    r = np.zeros(64, complex); r[0] = 1; zz, z1, over = err; C = {}
    for g, q, t in prog:
        if g == 'cz':
            k = tuple(sorted(q))
            if k not in C:
                a, b = k; M = sup(CZ[k])
                for A, e in ((on({a: Z, b: Z}), zz[a]), (on({a: Z}), z1[a, 0]), (on({b: Z}), z1[a, 1])):
                    M = ((np.cos(e) ** 2 * np.eye(64) + np.sin(e) ** 2 * sup(A)) if twirl else sup(rot(A, e))) @ M
                C[k] = (1 - dep) * M + dep * DEP[k] @ M
            r = C[k] @ r
        else:
            U = np.diag([np.exp(-.5j * t), np.exp(.5j * t)]) if g == 'rz' else rot(X, over[q[0]] * (1 if g == 'sx' else 2)) @ (SX if g == 'sx' else X)
            R = r.reshape([2] * 6); ax = 2 - q[0]
            R = np.moveaxis(np.tensordot(U, R, (1, ax)), 0, ax); R = np.moveaxis(np.tensordot(U.conj(), R, (1, ax + 3)), 0, ax + 3); r = R.reshape(64)
    p = np.real(np.diag(r.reshape(8, 8)))
    for q in range(3):
        f = np.array([p[i ^ (1 << q)] for i in range(8)]); p = (1 - ro) * p + ro * f
    return p
def versions(prog, err, dep, ro, n, rng):
    """Mean outcome law over n random versions of a circuit: the signs of the CZ errors are drawn anew at every CZ."""
    zz, z1, over = err; T = {}; tot = 0
    for k in DEP:
        for sa in (1, -1):
            for sb in (1, -1):
                a, b = k; V = rot(on({a: Z, b: Z}), sa * sb * zz[a]) @ rot(on({a: Z}), sa * z1[a, 0]) @ rot(on({b: Z}), sb * z1[a, 1]); M = sup(V @ CZ[k]); T[k, sa, sb] = ((1 - dep) * M + dep * DEP[k] @ M)
    r = np.zeros((64, n), complex); r[0] = 1; pick = rng.integers(0, 4, (sum(g[0] == 'cz' for g in prog), n)); c = 0
    for g, q, t in prog:
        if g == 'cz':
            k = tuple(sorted(q)); new = np.empty_like(r)
            for w, (sa, sb) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))): I = pick[c] == w; new[:, I] = T[k, sa, sb] @ r[:, I]
            r = new; c += 1
        else:
            U = np.diag([np.exp(-.5j * t), np.exp(.5j * t)]) if g == 'rz' else rot(X, over[q[0]] * (1 if g == 'sx' else 2)) @ (SX if g == 'sx' else X); r = sup(on({q[0]: U})) @ r
    p = np.real(r[[9 * i for i in range(8)]])
    for q in range(3): p = (1 - ro) * p + ro * p[[i ^ (1 << q) for i in range(8)]]
    return p.T
def summary(pr, err, dep, tw, ro):
    d = target(); o = {}
    for m in (1, 3):
        s, n, z = (run(pr[f'{k}{m}'], err, dep, tw, ro) for k in ('source', 'null', 'zero')); o[m] = (z[0], np.sum((estimate(s, n, z[0], m) - d) ** 2))
    return o
def attempt(pr, err, dep, ro, rng):
    from hardware2 import BLOCKS, analyse
    b = {k: np.array([sum(rng.multinomial(100, v / v.sum()) for v in versions(pr[k], err, dep, ro, 50, rng)) for _ in range(n)], float) for k, n in BLOCKS.items()}
    o, up, plain, ratio, ok = analyse(b, target()); return [o[3]['F'], o[3]['scores']['calibrated'].mean(), plain, *ok]
if __name__ == '__main__':
    pr = program(); rng = np.random.default_rng(int(sys.argv[2])); DP = float(os.environ.get('DEP', .0055))
    draw = lambda s: (rng.normal(0, s, 3), rng.normal(0, s, (3, 2)), rng.normal(0, s / 4, 3))
    if sys.argv[1] == 'bias':
        for s in [float(x) for x in sys.argv[3].split(',')]:
            A = np.array([[x for tw in (False, True) for x in summary(pr, draw(s), DP, tw, .005)[3]] for _ in range(100)]); A = np.array(A); q = lambda c: '%.1e (%.0e to %.0e)' % (np.median(A[:, c]), *np.quantile(A[:, c], [.1, .9]))
            print('gate error %.3f: ordinary gates, clean runs %.2f, bias %s | randomized gates, clean runs %.2f, bias %s' % (s, np.median(A[:, 0]), q(1), np.median(A[:, 2]), q(3)))
    else:
        s, n = float(sys.argv[3]), int(sys.argv[4])
        for _ in range(n): print(' '.join('%.4g' % x for x in attempt(pr, draw(s), DP, .005, rng)), flush=True)
