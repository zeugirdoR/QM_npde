"""Second blind test of the misfit magnifier on ibm_kingston: is the shift that all sources shared gone?

Plan, fixed and committed before any job of this test
-----------------------------------------------------
The first blind test (hardware3.py) met its criteria, but about 9e-6 of its mean squared error of 4.3e-5 was one shift, the same for
every source. This test uses the two changes of balanced.py. In half of the runs the source and the fit exchange roles, and the
runs of every source are shared among four sets of three qubits, which work side by side in one circuit.

Sources: 24 new ones, drawn as in hardware3.py by --seal and kept in a file outside the repository, which nobody looks at before the
estimates are saved. Its salted fingerprint (SHA-256) is in results/hardware4.json and is committed with this plan.
Every source gets 30,000 uses in all: 10,000 runs at m = 3, a quarter on each set. On each set 1,125 runs of the ordinary and of the
swapped circuit, and 125 bare runs of each, from which the contrasts are computed. There is no other calibration.

Scouting job, at most 30 s: six sets of qubits with the smallest expected error, no two sharing or touching a qubit, side by side,
5,000 runs of a public source forwards and backwards. The four that return to 000 most often are used. If their average is below
0.85 the test stops.
Main job, at most 60 s: 60,000 runs in interleaved blocks of 125, gates and readout randomized (5 versions of 25 runs a block).

Criteria
  1  main: the mean score of the 24 sources is below 7/(4 x 30000) = 5.83e-5 with a one-sided 95% margin (t with 23 degrees of
     freedom). This is the limit for unbiased estimates from any measurement on separate copies, so plain sampling is covered.
  2  the shared shift is less than half of what it was: the squared length of the mean residual over the 24 sources, minus the
     part expected from the scatter, is below 4.5e-6.
  3  the regression slope of all 168 estimated amplitudes on the true ones is within 0.95 to 1.05.
The result is reported whatever it is, next to the earlier tests.
Rehearsal (results/rehearse4.txt):
For an extra shift as large as the one seen,
  * If the swap removes the extra shift: criteria 1, 2, 3 hold in 100%, 100%, 100%.
  * If the swap does not remove it, and it differs between the sets: criteria 1, 2, 3 hold in 100%, 94%, 100%.
  * If the swap does not remove it, and it is the same on every set: criteria 1, 2, 3 hold in 92%, 0%, 100%.
As before, the sources are small circuits that we can run backwards, and success would not show a gain for ordinary data.

  python hardware4.py --rehearse SEED N A CASE   N simulated tests with an extra shift of squared size A on every set. CASE is
                                                 cancel (the swap removes it), sets (it does not, and the sets differ) or
                                                 same (it does not, and it is the same on every set)
  python hardware4.py --seal | --scout | --real | --job ID | --estimate | --open | --report      as in hardware3.py
"""
import argparse, hashlib, json, pathlib, secrets, sys
import numpy as np
from balanced import combine
from hardware import LIMIT
from hardware3 import N, PUBLIC, draw, usage
from selfcal import truth

OUT = pathlib.Path(__file__).with_name("results") / "hardware4.json"
SECRET = pathlib.Path.home() / ".misfit_magnifier_sources_4.json"
SETS, SHOTS, KEEP, SHIFT = 4, 125, .85, 4.5e-6
BLOCKS = {"flat+": 9, "flat-": 9, "bare+": 1, "bare-": 1}          # blocks of 125 runs per source
ORDER = [k for _, k in sorted(((i + .5) / n, k) for k, n in BLOCKS.items() for i in range(n))]


def estimates(c):
    """c: kind -> counts (sources, sets, 8). Uses nothing but the counts."""
    f = {k: v / v.sum(2, keepdims=True) for k, v in c.items()}; e = {s: np.array([combine(x, y) for x, y in zip(f["flat" + s], f["bare" + s])]) for s in "+-"}
    return {"ordinary": e["+"].tolist(), "swapped": (-e["-"]).tolist(), "balanced": ((e["+"] - e["-"]) / 2).tolist()}


def shared(R): m = R.mean(0); return m @ m - R.var(0, ddof=1).sum() / len(R)


def score(est, D):
    E = np.array(est["balanced"]); R = E - D; s = np.sum(R ** 2, 1); up = s.mean() + 1.714 * s.std(ddof=1) / N ** .5; slope = np.sum(E * D) / np.sum(D * D)
    return {"scores": s, "up": up, "shift": shared(R), "slope": slope, "halves": [shared(np.array(est[k]) - D) for k in ("ordinary", "swapped")], "met": (up < LIMIT, shared(R) < SHIFT, .95 < slope < 1.05)}


def report(d):
    if "scout" in d: print("scouting job", d["scout"]["job"], f"({d['scout'].get('quantum_seconds')} s):", ", ".join(f"{q} {F:.3f}" for q, F in zip(d["scout"]["sets"], d["scout"].get("clean", []))))
    if "sources" not in d: return
    e = d["real"]; D = np.array([truth(t) for t in d["sources"]]); r = score(d["estimates"], D); say = lambda x: "met" if x else "NOT met"
    print("second blind test: " + ", ".join(f"{k} {e[k]}" for k in ("machine", "job", "quantum_seconds", "date", "two_qubit_gates", "sets")))
    print("  true angles   " + " ".join(f"{np.arcsin(np.linalg.norm(x)):.3f}" for x in D)); print("  scores / 1e-5 " + " ".join(f"{1e5 * x:.1f}" for x in r["scores"]))
    print(f"  criterion 1  mean score {r['scores'].mean():.2e}, 95% upper bound {r['up']:.2e}, limit for separate copies {LIMIT:.2e}   {say(r['met'][0])}")
    print(f"  criterion 2  squared size of the shared shift {r['shift']:.1e}, to be below {SHIFT:.1e}   {say(r['met'][1])}")
    print(f"  criterion 3  slope of the estimates on the truth {r['slope']:.3f}   {say(r['met'][2])}")
    print("  for comparison, shared shift of the ordinary half %.1e, of the swapped half %.1e" % tuple(r["halves"]))


def rehearse(seed, n, A, case):
    from balanced import chip, templates
    from selfcal import law
    T, rng = templates(), np.random.default_rng(seed); vec = lambda: (lambda u: u / np.linalg.norm(u))(rng.standard_normal(7)) * A ** .5
    for _ in range(n):
        ch = [chip(.004, rng) for _ in range(SETS)]; S = [draw(rng) for _ in range(N)]; D = np.array([truth(t) for t in S]); c = {k: np.zeros((N, SETS, 8)) for k in BLOCKS}
        for j, t in enumerate(S):
            for l in range(SETS):
                for k in BLOCKS: c[k][j, l] = sum(rng.multinomial(25, p) for p in law(T[k], t, ch[l], rng, 5 * BLOCKS[k]))
        est = estimates(c); x = {"cancel": lambda: 0., "sets": lambda: np.mean([vec() + vec() for _ in range(SETS)], 0) / 2 ** .5, "same": vec}[case](); est["balanced"] = (np.array(est["balanced"]) + x).tolist(); r = score(est, D)
        print("%.4g %.4g %.4g %.4g %.4g %d %d %d" % (r["scores"].mean(), r["up"], r["shift"], r["slope"], r["halves"][0], *r["met"]), flush=True)


def generic(kind):
    """The circuit compiled once for three qubits in a line, so that all sets run the same gates at the same time."""
    import itertools
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    import balanced, selfcal
    c = selfcal.build(kind) if kind == "echo3" else balanced.build(kind); size = lambda b: (b.count_ops()["cz"], b.depth(), b.size())
    return min((transpile(c, coupling_map=CouplingMap([[0, 1], [1, 0], [1, 2], [2, 1]]), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=s, initial_layout=list(p)) for p in itertools.permutations(range(3)) for s in range(5)), key=size)


def place(backend, sets, kind):
    """One circuit with a copy on every set. Bits 3s, 3s+1, 3s+2 hold the three qubits of set s."""
    from qiskit import ClassicalRegister, QuantumCircuit
    g = generic(kind); ix = lambda x: g.find_bit(x).index; c = QuantumCircuit(backend.num_qubits); c.add_register(ClassicalRegister(3 * len(sets), "meas")); body = [i for i in g.data if i.operation.name != "measure"]
    for i in body:
        for s in sets:
            q = [s[ix(x)] for x in i.qubits]
            if i.operation.name == "cz" and tuple(q) not in backend.target["cz"]: q = q[::-1]
            c.append(i.operation, q)
    while c.data[-1].operation.name == "barrier": c.data.pop()
    for i in g.data:
        if i.operation.name == "measure":
            for n, s in enumerate(sets): c.measure(s[ix(i.qubits[0])], 3 * n + ix(i.clbits[0]))
    return c


def split(counts, sets):
    """Counts of the joint circuit -> counts (sets, 8)."""
    o = np.zeros((sets, 8), int)
    for k, v in counts.items():
        for s in range(sets): o[s, int(k, 2) >> 3 * s & 7] += v
    return o


def choose(backend, n=6):
    """Lines of three qubits with the smallest expected error, no two sharing or touching a qubit."""
    from hardware2 import lines
    t = backend.target; nb = {}
    for a, b in t["cz"]: nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    out, used = [], set()
    for l in lines(backend, 30) or []:
        if not used & set(l): out.append(list(l)); used |= set(l).union(*(nb[q] for q in l))
        if len(out) == n: return out
    sys.exit("Not enough separate sets of qubits.")


def session(cap, randomizations, runs):
    import hardware2
    service, backend, s = hardware2.session(cap); s.options.twirling.num_randomizations = randomizations; s.options.twirling.shots_per_randomization = runs; return service, backend, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); ap.add_argument("--rehearse", nargs=4); [ap.add_argument(f, action="store_true") for f in ("--seal", "--scout", "--real", "--estimate", "--open", "--report")]; a = ap.parse_args()
    if a.rehearse: rehearse(int(a.rehearse[0]), int(a.rehearse[1]), float(a.rehearse[2]), a.rehearse[3]); return
    d = json.loads(OUT.read_text()) if OUT.exists() else {}; save = lambda: OUT.write_text(json.dumps(d, indent=1)); finger = lambda: hashlib.sha256(SECRET.read_bytes()).hexdigest()
    if a.seal:
        if "seal" in d or SECRET.exists(): sys.exit("The sources were already drawn. Stopping.")
        rng = np.random.default_rng(secrets.randbits(128)); SECRET.touch(mode=0o600); SECRET.write_text(json.dumps({"salt": secrets.token_hex(32), "sources": [draw(rng).tolist() for _ in range(N)]})); d["seal"] = finger(); save(); print("sealed:", d["seal"])
    elif a.scout:
        if "scout" in d: sys.exit("The scouting job was already sent. Stopping.")
        _, backend, s = session(30, 50, 100); L = choose(backend); job = s.run([(place(backend, L, "echo3"), PUBLIC)], shots=5000); d["scout"] = {"job": job.job_id(), "machine": backend.name, "sets": L}; save(); print("Job sent:", d["scout"], flush=True)
        res = job.result(); usage(job, d["scout"]); d["scout"]["clean"] = [float(x[0] / x.sum()) for x in split(res[0].data.meas.get_counts(), len(L))]; save(); report(d)
    elif a.real or a.job:
        service, backend, s = session(60, 5, 25)
        if a.job: job = service.job(a.job)
        else:
            if "real" in d: sys.exit("The main job was already sent. Stopping.")
            if finger() != d["seal"]: sys.exit("The sources do not match the committed fingerprint. Stopping.")
            best = np.argsort(d["scout"]["clean"])[::-1][:SETS]
            if np.mean(np.array(d["scout"]["clean"])[best]) < KEEP: sys.exit("The sets of qubits are not clean enough. The test stops here.")
            L = [d["scout"]["sets"][i] for i in best]; S = json.loads(SECRET.read_text())["sources"]; c = {k: place(backend, L, k) for k in BLOCKS}
            job = s.run([(c[k], S) for k in ORDER], shots=SHOTS); d["real"] = {"job": job.job_id(), "machine": backend.name, "sets": L, "two_qubit_gates": {k: c[k].count_ops()["cz"] // SETS for k in BLOCKS}}; save(); print("Job sent:", d["real"], flush=True)
        res = job.result(); usage(job, d["real"]); C = {k: np.zeros((N, SETS, 8), int) for k in BLOCKS}
        for k, r in zip(ORDER, res, strict=True):
            for j in range(N): C[k][j] += split(r.data.meas.get_counts(j), SETS)
        d["real"]["counts"] = {k: v.tolist() for k, v in C.items()}; save(); print("counts saved,", {k: int(v.sum()) for k, v in C.items()}, d["real"]["quantum_seconds"], "s")
    elif a.estimate: d["estimates"] = estimates({k: np.array(v, float) for k, v in d["real"]["counts"].items()}); save(); print("estimates saved")
    elif a.open:
        if "estimates" not in d: sys.exit("Save the estimates first.")
        if finger() != d["seal"]: sys.exit("The sources do not match the committed fingerprint. Stopping.")
        d.update(json.loads(SECRET.read_text())); save(); report(d)
    else: report(d)


if __name__ == "__main__": main()
