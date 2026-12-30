"""Removing the constant shift that the blind test left (hardware3.py, diagnose3.py), without any reference source.

A constant shift looks exactly like a misfit, so one circuit cannot tell them apart. Two changes, neither costs extra uses:
  swap  in half of the runs the source U and the fit V exchange roles. The misfit changes sign and the shift, which comes mostly
        from the parts that both circuits share, does not. Half the difference of the two estimates keeps the misfit and drops the
        shift, as in weighing twice with the pans exchanged. The swapped circuit is read in the frame of U instead of V, which
        adds an error of second order in the misfit.
  sets  the runs of every source are shared among several separate sets of three qubits, whose shifts differ.
Contrasts come from bare runs, as in selfcal.py, for each circuit and each set. Simulation only.

  python balanced.py frame            error from the changed frame, without noise, for 1000 sources
  python balanced.py test SEED N R    N sources, each on 4 new sets of qubits with a random error of R per CZ, all of a few kinds
"""
import json, pathlib, sys
import numpy as np
from hardware import FLAT, W, estimate
from rehearse2 import CZ, P, SX, X, Z, on, rot, sup
from selfcal import FIT, LIMIT, contrast, law, truth
from hardware3 import draw
FILE = pathlib.Path(__file__).with_name("results") / "circuits4.json"


def build(kind):
    """kind: flat or bare, then + (ordinary) or - (source and fit exchanged). The two reflections are the same gates in both."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from circ import fit, flip0
    t = ParameterVector("t", 5); U, V, S, c = QuantumCircuit(3), fit(), QuantumCircuit(3), QuantumCircuit(3); flip0(S)
    for i in range(3): U.ry(FIT[i] + t[i], i)
    for i in range(2): U.cx(i, i + 1); U.ry(t[3 + i], i); U.cx(i, i + 1)
    A, B = (U, V) if kind[-1] == "+" else (V, U)
    for g in (A, B.inverse(), S, B, A.inverse(), S, A, B.inverse()):
        if g is S: c.barrier()
        c.compose(g, inplace=True)
        if g is S: c.barrier()
    if kind[:4] == "flat": c.h(range(3))
    c.measure_all(); return c


def templates():
    if FILE.exists(): return json.loads(FILE.read_text())
    import itertools
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from hardware2 import cost, lines
    be = FakeKingston(); line = lines(be)[0]; out = {}
    for kind in ("flat+", "flat-", "bare+", "bare-"):
        c = build(kind); b = min((transpile(c, be, optimization_level=3, seed_transpiler=s, initial_layout=list(p)) for p in itertools.permutations(line) for s in range(3)), key=lambda x: cost(x, be)); ix = lambda x: b.find_bit(x).index; meas = {ix(g.qubits[0]): ix(g.clbits[0]) for g in b.data if g.operation.name == "measure"}
        val = [[float(g.operation.params[0]) if g.operation.params else 0. for g in b.assign_parameters(list(x)).data] for x in np.vstack([np.zeros(5), np.eye(5)])]
        out[kind] = [(g.operation.name, [meas[ix(q)] for q in g.qubits], [val[0][i]] + [val[j + 1][i] - val[0][i] for j in range(5)]) for i, g in enumerate(b.data) if g.operation.name not in ("measure", "barrier")]
    FILE.write_text(json.dumps(out)); return out


def chip(rate, rng):
    """A set of qubits whose random errors are of a few kinds only, which gives larger shifts than the chips of selfcal.py."""
    C = {}
    for k in CZ:
        a, b = k; M = CZ[k]; w = rng.dirichlet(.1 * np.ones(15)) * rate
        for A in (on({a: Z, b: Z}), on({a: Z}), on({b: Z})): M = rot(A, rng.normal(0, .012)) @ M
        M = sup(M); C[k] = (1 - rate) * M + sum(w[i - 1] * sup(on({a: P[i // 4], b: P[i % 4]})) for i in range(1, 16)) @ M
    return C, [rot(Z, rng.normal(0, .003)) @ rot(X, rng.normal(0, .003)) @ SX for _ in range(3)], .005


def combine(flat, bare):
    """flat, bare: frequencies of the sets of one circuit. Weights F^2, the information that a run carries at contrast F."""
    F = np.array([contrast(f, b[0]) for f, b in zip(flat, bare)]); q = sum(x ** 2 * (1 + (8 * f - 1) / x) for f, x in zip(flat, F)) / np.sum(F ** 2)
    return estimate(np.maximum(q, 1e-3) / 8, FLAT, 1., 3)


def main():
    a = sys.argv[1]; T = templates(); rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0); none = ({k: sup(CZ[k]) for k in CZ}, [SX] * 3, 0.)
    if a == "frame":
        print({k: sum(g[0] == "cz" for g in v) for k, v in T.items()}); e = []
        for _ in range(1000): t = draw(rng); d = truth(t); p, q = (estimate(law(T[k], t, none, rng, 1)[0], FLAT, 1., 3) for k in ("flat+", "flat-")); e.append((np.sum((p - d) ** 2), np.sum(((p - q) / 2 - d) ** 2)))
        e = np.array(e); print("no noise, squared error: ordinary %.1e, ordinary and swapped: mean %.1e, largest %.1e; limit %.2e" % (e[:, 0].max(), e[:, 1].mean(), e[:, 1].max(), LIMIT)); return
    for _ in range(int(sys.argv[3])):
        t = draw(rng); d = truth(t); L = [{k: law(T[k], t, c, rng, 180).mean(0) for k in T} for c in (chip(float(sys.argv[4]), rng) for _ in range(4))]; o = []
        for K in (1, 4):
            for swap in (False, True):
                est = lambda dr: (lambda e: (e["+"] - e["-"]) / 2 if swap else e["+"])({s: combine([dr(x["flat" + s], 9000) for x in L[:K]], [dr(x["bare" + s], 1000) for x in L[:K]]) for s in ("+-" if swap else "+")})
                part = K * (2 if swap else 1); left = np.sum((est(lambda p, n: p) - d) ** 2); o += [left, np.mean([np.sum((est(lambda p, n: rng.multinomial(n // part, p) / (n // part)) - d) ** 2) for _ in range(40)])]
        print(" ".join("%.4g" % x for x in o), "%.3f" % np.mean([contrast(x["flat+"], x["bare+"][0]) for x in L]), flush=True)


if __name__ == "__main__": main()
