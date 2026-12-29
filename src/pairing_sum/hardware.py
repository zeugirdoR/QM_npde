"""The 1997 pairing sum on four qubits: three observations and one query point.

Plan, fixed and committed before the hardware run
-------------------------------------------------
Observations -1.5, -1.0 and 1.5. Query points x = -3, -2.5, ..., 3 (13 circuits, 4096 shots each, one job on
ibm_kingston, IBM Open Plan, no error suppression). Qubit 0 is the query and qubits 1-3 are the observations.
Each of the 13 circuits is H on all qubits, exp(i theta_ab Z_a Z_b) on all six pairs, H on all qubits, then measurement, with
    theta_ab = (pi/4) * mean over s in {.15, .4, 1.1, 3} of exp(-(x_a - x_b)^2 / (2 s)).
The mean over s puts every assignment of a width to each pair into the amplitude without another qubit.

  record A  shots in which all four qubits read 1. Its rate is |amplitude|^2, a sum over graphs in which every vertex
            has odd degree. The three pairings are the leading terms for small angles. Normalized over x.
  record B  every shot, using only the query qubit: P(query = 1) = (1 - prod_j cos 2 theta_0j) / 2. For small angles this is
            an ordinary kernel average with kernel theta^2. Normalized over x.

Criteria
  1  record A is closer in squared Hellinger distance to its own exact curve than to the exact curve of B,
     and its largest rate is at x = 1.5, the isolated observation.
  2  interference between pairings, from two more circuits of 4096 shots: observations -0.6, 0, 0.6 and query 0.3, with 0.4 in
     place of pi/4, once as above and once with the sign of the coupling between observations 2 and 3 reversed. This changes
     the sign of one pairing and leaves the probability of every single pairing unchanged. Without interference the
     two rates of 1111 would agree to leading order. Met if the first exceeds the second by more than 3 standard errors.
  3  record B, from the same shots, is closer to its own exact curve than to that of A, and gives x < 0 more than half its mass.
This tests the circuit. It is not a test of density estimation: three observations are far too few.

  python hardware.py              noise model of ibm_fez
  python hardware.py --ideal      no noise
  python hardware.py --real       one job on ibm_kingston (stops unless the account is on the free Open Plan)
  python hardware.py --job ID     fetch a finished job again
  python hardware.py --report     scores from the saved counts (NumPy only)
"""
import argparse, itertools, json, pathlib, sys
import numpy as np

OUT = pathlib.Path(__file__).with_name("results") / "hardware.json"
X = np.array([-1.5, -1.0, 1.5]); XS = np.linspace(-3, 3, 13); S = np.array([.15, .4, 1.1, 3.]); T0 = np.pi / 4; SHOTS = 4096
PAIRS = list(itertools.combinations(range(4), 2)); XC = np.array([-.6, 0, .6]); QC = .3; TC = .4


def angles(x, data=X, t=T0):
    p = np.r_[x, data]; return t * np.exp(-(p[:, None] - p[None]) ** 2 / (2 * S[:, None, None])).mean(0)


def control(sign):
    t = angles(QC, XC, TC); t[2, 3] *= sign; t[3, 2] *= sign; return t


def rate(t):
    e = np.array(list(itertools.product([1, -1], repeat=4))); return abs((e.prod(1) * np.exp(1j * sum(t[i, j] * e[:, i] * e[:, j] for i, j in PAIRS))).mean()) ** 2


def exact():
    t = [angles(x) for x in XS]; return np.array([rate(u) for u in t]), np.array([(1 - np.prod(np.cos(2 * u[0, 1:]))) / 2 for u in t]), np.array([rate(control(k)) for k in (1, -1)])


def circuit(t):
    from qiskit import QuantumCircuit
    q = QuantumCircuit(4); q.h(range(4))
    for i, j in PAIRS: q.rzz(-2 * t[i, j], i, j)
    q.h(range(4)); q.measure_all(); return q


def compiled(backend):
    from qiskit import transpile
    two = lambda cs: np.mean([sum(g.operation.num_qubits == 2 for g in c.data) for c in cs])
    cs = min((transpile([circuit(t) for t in [angles(x) for x in XS] + [control(1), control(-1)]], backend, optimization_level=3, seed_transpiler=k) for k in range(6)), key=two)
    return cs, float(two(cs))


def hell(p, q): return float(1 - np.sqrt(p / p.sum() * q / q.sum()).sum())


def report(d, name):
    A, B, C = exact(); K = d["counts"][13:]; pc = np.array([k.get("1111", 0) / sum(k.values()) for k in K]); sc = np.sqrt(sum(p * (1 - p) / sum(k.values()) for p, k in zip(pc, K)))
    d = {**d, "counts": d["counts"][:13]}; n = np.array([sum(c.values()) for c in d["counts"]]); a = np.array([c.get("1111", 0) for c in d["counts"]]) / n
    b = np.array([sum(v for k, v in c.items() if k[-1] == "1") for c in d["counts"]]) / n
    r = np.random.default_rng(0); boot = lambda p, own, other: np.std([hell(q, other) - hell(q, own) for q in r.binomial(n, p, (2000, len(n))) / n])
    c1 = hell(a, A) < hell(a, B) and XS[a.argmax()] == 1.5; c2 = (pc[0] - pc[1]) / sc; left = b[XS < 0].sum() / b.sum(); c3 = hell(b, B) < hell(b, A) and left > .5
    print(f"{name}: two-qubit gates {d.get('two_qubit_gates', float('nan')):.1f}, shots {n.sum()} + {sum(sum(k.values()) for k in K)}, " + ", ".join(f"{k} {d[k]}" for k in ("machine", "job", "quantum_seconds", "date") if k in d))
    print(f"  A  Hellinger^2 x1000 to own exact curve {1e3*hell(a,A):.2f}, to curve B {1e3*hell(a,B):.1f} (difference s.e. {1e3*boot(a,A,B):.1f}); peak at x = {XS[a.argmax()]}   criterion 1 {'met' if c1 else 'NOT met'}")
    print(f"  interference: rate {pc[0]:.4f}, one sign reversed {pc[1]:.4f} (exact {C[0]:.4f}, {C[1]:.4f}); difference {c2:.1f} s.e.   criterion 2 {'met' if c2 > 3 else 'NOT met'}")
    print(f"  B  Hellinger^2 x1000 to own exact curve {1e3*hell(b,B):.2f}, to curve A {1e3*hell(b,A):.1f} (difference s.e. {1e3*boot(b,B,A):.1f}); share at x < 0 {left:.3f} (exact {B[XS<0].sum()/B.sum():.3f})   criterion 3 {'met' if c3 else 'NOT met'}")
    print("  x        " + " ".join(f"{x:6.1f}" for x in XS)); [print(f"  {k:9s}" + " ".join(f"{v:6.3f}" for v in w)) for k, w in (("A exact", A), ("A counted", a), ("B exact", B), ("B counted", b))]


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f) for f in ("--job", "--backend")]; [ap.add_argument(f, action="store_true") for f in ("--ideal", "--real", "--report")]; a = ap.parse_args()
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a.report: [report(d[k], k) for k in ("ideal", "noise_model", "real") if k in d]; return
    if a.real or a.job:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        service = QiskitRuntimeService(name="droplet-open"); act = service.active_instance()
        if [i["plan"] for i in service.instances() if i["crn"] == act] != ["open"]: sys.exit("Not on the free Open Plan. Stopping.")
        key = "real"; e = d.get(key, {})
        if a.job: job = service.job(a.job)
        else:
            if key in d: sys.exit("A hardware run is already saved. Stopping.")
            backend = service.backend(a.backend or "ibm_kingston"); cs, g = compiled(backend); sampler = SamplerV2(mode=backend); sampler.options.max_execution_time = 60
            job = sampler.run(cs, shots=SHOTS); print("Job sent:", job.job_id(), flush=True); e = {"job": job.job_id(), "machine": backend.name, "two_qubit_gates": g}
        res = job.result(); u = job.metrics().get("usage", {}); e.update(quantum_seconds=u.get("quantum_seconds", u.get("qpu_charge_time_seconds")), date=str(job.creation_date)[:10])
        e["counts"] = [r.data.meas.get_counts() for r in res]
    else:
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeFez
        key = "ideal" if a.ideal else "noise_model"; fez = FakeFez(); cs, g = compiled(fez); sim = AerSimulator() if a.ideal else AerSimulator.from_backend(fez)
        e = {"machine": "simulator" if a.ideal else "noise model of ibm_fez", "two_qubit_gates": g, "counts": sim.run(cs, shots=SHOTS, seed_simulator=1).result().get_counts()}
    d[key] = e; OUT.write_text(json.dumps(d, indent=1)); report(e, key)


if __name__ == "__main__": main()
