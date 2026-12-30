"""The misfit magnifier on three qubits of ibm_kingston.

Plan, fixed and committed before the hardware run
-------------------------------------------------
The source is a known three-qubit circuit U (circ.py): the product fit V with slightly wrong angles and two weak hidden links.
Its misfit is a vector d of 7 amplitudes with angle 0.098, known by design. The aim is to measure d.
  m = 1   prepare U, undo V, Hadamard on every qubit, measure. One use of U per shot.
  m = 3   the same after one round of the two reflections. Three uses of U or its inverse per shot.
One repeat is 30,000 uses of U: 30,000 shots at m = 1 or 10,000 shots at m = 3. Ten repeats at m = 3, two at m = 1.
Calibration, from the same compiled circuits with the misfit switched off: outcome frequencies (30,000 shots at each
m), and without the Hadamards the fraction F of runs that return to zero (10,000 shots each).
Total 48 circuits of 5,000 shots in one interleaved job on ibm_kingston, IBM Open Plan, no error suppression, at most 120 s.
The estimate divides the frequencies by the calibration, corrects the contrast by F, takes square roots, undoes the Hadamards
and divides the angle by m. The score of a repeat is |estimate - d|^2.

Criteria
  1  main: the mean score at m = 3 is below 7/(4 x 30000) = 5.83e-5, with a one-sided 95% margin (t with 9 degrees of
     freedom). This is the limit for unbiased estimates from any measurement on 30,000 separate copies.
  2  the mean score at m = 3 is below the mean score at m = 1. For m = 1 the best of three analyses counts: full calibration,
     F only, no calibration.
  3  the misfit is really magnified: the angle seen at m = 3 is between 2.5 and 3.5 times the angle seen at m = 1.
In 2,000 simulated runs with the noise model of ibm_kingston, criteria 1, 2 and 3 held in 91%, 86% and 100%, all three in 81%.
Success would show that the circuit measures a small misfit better than separate copies allow, for a source that is itself a
circuit. The calibration uses a version of the source with the misfit switched off, which a real unknown source may not offer,
so the score at m = 3 with F only and with no calibration is reported too. It would not show a gain for ordinary data.

  python hardware.py              noise model of ibm_kingston
  python hardware.py --ideal      no noise
  python hardware.py --rehearse   how often the criteria hold with the noise model
  python hardware.py --real       one job on ibm_kingston (stops unless the account is on the free Open Plan)
  python hardware.py --job ID     fetch a finished job again
  python hardware.py --report     scores from the saved counts (NumPy only)
"""
import argparse, json, pathlib, sys
import numpy as np

OUT = pathlib.Path(__file__).with_name("results") / "hardware.json"
SHOTS, USES, LIMIT = 5000, 30000, 7 / (4 * 30000)
BLOCKS = {"source3": 20, "null3": 6, "source1": 12, "null1": 6, "zero3": 2, "zero1": 2}   # circuits of each kind
ORDER = [k for _, k in sorted(((i + .5) / n, k) for k, n in BLOCKS.items() for i in range(n))]
W = np.array([[(-1) ** bin(i & j).count("1") for j in range(8)] for i in range(8)]) / 8 ** .5
FLAT = np.ones(8) / 8


def target():
    """The seven misfit amplitudes, computed without Qiskit. Qubit i is bit i of the index."""
    import ast
    src = pathlib.Path(__file__).with_name("circ.py").read_text(); par = {}
    for t in ast.parse(src).body:
        if isinstance(t, ast.Assign) and t.targets[0].id in ("LINK", "SHIFT"): par[t.targets[0].id] = ast.literal_eval(t.value)
    fit = [0.9, 1.3, 1.1]
    def ry(v, t, q):
        v = v.reshape([2] * 3); c, s = np.cos(t / 2), np.sin(t / 2); return np.moveaxis(np.tensordot([[c, -s], [s, c]], v, (1, 2 - q)), 0, 2 - q).reshape(8)
    def cx(v, a, b): return v[[i ^ ((i >> a & 1) << b) for i in range(8)]]
    v = np.eye(8)[0]
    for q in range(3): v = ry(v, fit[q] + par["SHIFT"][q], q)
    for q, t in enumerate(par["LINK"]): v = cx(ry(cx(v, q, q + 1), t, q), q, q + 1)
    for q in range(3): v = ry(v, -fit[q], q)
    return v[1:] * np.sign(v[0])


def angle(p, p0, F):
    q = p / p0; q = 1 + (q / q.mean() - 1) / F; a = W @ np.sqrt(np.maximum(q, 1e-3) / 8); s = np.linalg.norm(a[1:]); return np.arctan2(s, a[0]), a[1:] / s


def estimate(p, p0, F, m): t, u = angle(p, p0, F); return u * np.sin(t / m)


def analyse(blocks, d):
    """blocks: kind -> array (circuits, 8) of counts in time order."""
    f = {k: v / v.sum(1, keepdims=True) for k, v in blocks.items()}; out = {}
    for m, reps in ((3, 10), (1, 2)):
        r = f[f"source{m}"].reshape(reps, -1, 8).mean(1); c0 = f[f"null{m}"].mean(0); F = f[f"zero{m}"].mean(0)[0]
        out[m] = {"F": F, "angle": angle(r.mean(0), c0, F)[0], "mean": estimate(r.mean(0), c0, F, m),
                  "scores": {k: np.array([np.sum((estimate(x, *a, m) - d) ** 2) for x in r]) for k, a in (("calibrated", (c0, F)), ("F only", (FLAT, F)), ("none", (FLAT, 1.)))}}
    s = out[3]["scores"]["calibrated"]; upper = s.mean() + 1.833 * s.std(ddof=1) / 10 ** .5; plain = min(v.mean() for v in out[1]["scores"].values()); ratio = out[3]["angle"] / out[1]["angle"]
    return out, upper, plain, ratio, (upper < LIMIT, s.mean() < plain, 2.5 < ratio < 3.5)


def blocks_of(counts):
    b = {k: [] for k in BLOCKS}
    for k, c in zip(ORDER, counts, strict=True): b[k].append([c.get(format(i, "03b"), 0) for i in range(8)])
    return {k: np.array(v, float) for k, v in b.items()}


def report(e, name):
    d = target(); o, up, plain, ratio, ok = analyse(blocks_of(e["counts"]), d); say = lambda x: "met" if x else "NOT met"
    print(f"{name}: " + ", ".join(f"{k} {e[k]}" for k in ("machine", "job", "quantum_seconds", "date", "two_qubit_gates", "qubits") if k in e))
    for m in (1, 3): print(f"  m = {m}: clean runs {o[m]['F']:.3f}, mean score " + ", ".join(f"{k} {v.mean():.2e}" for k, v in o[m]["scores"].items()) + "   repeats " + " ".join(f"{v:.1e}" for v in o[m]["scores"]["calibrated"]))
    print(f"  criterion 1  m = 3: {o[3]['scores']['calibrated'].mean():.2e}, 95% upper bound {up:.2e}, limit for separate copies {LIMIT:.2e}   {say(ok[0])}")
    print(f"  criterion 2  m = 3: {o[3]['scores']['calibrated'].mean():.2e}, m = 1 at its best {plain:.2e}   {say(ok[1])}")
    print(f"  criterion 3  angle at m = 3 over angle at m = 1: {ratio:.2f}   {say(ok[2])}")
    print("  misfit   " + " ".join(f"{x:7.4f}" for x in d))
    for m in (1, 3): print(f"  m = {m}    " + " ".join(f"{x:7.4f}" for x in o[m]["mean"]) + "   all repeats together")


def compiled(backend, seeds=8):
    from qiskit import transpile
    from qiskit.circuit import Parameter
    from circ import circuit
    z = Parameter("z"); out = {}
    def cost(t):                                                   # expected error of the gates and the readout
        return sum((backend.target[g.operation.name][tuple(t.find_bit(b).index for b in g.qubits)].error or 0) for g in t.data if g.operation.name in ("cz", "sx", "x", "rzz", "measure"))
    for m in (1, 3):
        for kind, flat in (("flat", True), ("zero", False)):
            out[kind, m] = min((transpile(circuit(m, tpl=z, flat=flat), backend, optimization_level=3, seed_transpiler=s) for s in range(seeds)), key=cost)
    jobs = {"source": ("flat", 1.), "null": ("flat", 0.), "zero": ("zero", 0.)}
    pubs = [(out[jobs[k[:-1]][0], int(k[-1])], [jobs[k[:-1]][1]]) for k in ORDER]
    info = {"two_qubit_gates": {f"m={m}": int(sum(g.operation.num_qubits == 2 for g in out["flat", m].data)) for m in (1, 3)},
            "qubits": {f"m={m}": sorted({out["flat", m].find_bit(b).index for g in out["flat", m].data for b in g.qubits}) for m in (1, 3)}}
    return pubs, info


def simulate(ideal, shots=SHOTS, seed=1):
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    be = FakeKingston(); pubs, info = compiled(be); sim = AerSimulator() if ideal else AerSimulator.from_backend(be)
    r = sim.run([c.assign_parameters(v) for c, v in pubs], shots=shots, seed_simulator=seed).result()
    return {"machine": "simulator" if ideal else "noise model of ibm_kingston", **info, "counts": r.get_counts()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); [ap.add_argument(f, action="store_true") for f in ("--ideal", "--real", "--report", "--rehearse")]; a = ap.parse_args()
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a.report: [report(d[k], k) for k in ("ideal", "noise_model", "real") if k in d]; return
    if a.rehearse:
        p = {k: v.sum(0) / v.sum() for k, v in blocks_of(simulate(False, 30000)["counts"]).items()}; rng = np.random.default_rng(0); t = target()
        r = np.array([analyse({k: rng.multinomial(SHOTS, p[k], n).astype(float) for k, n in BLOCKS.items()}, t)[4] for _ in range(2000)])
        print("share of 2000 simulated runs in which criteria 1, 2, 3 hold:", r.mean(0).round(3), "all three:", r.all(1).mean().round(3)); return
    if a.real or a.job:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        service = QiskitRuntimeService(name="droplet-open"); act = service.active_instance()
        if [i["plan"] for i in service.instances() if i["crn"] == act] != ["open"]: sys.exit("Not on the free Open Plan. Stopping.")
        key = "real"; e = d.get(key, {})
        if a.job: job = service.job(a.job)
        else:
            if key in d: sys.exit("A hardware run is already saved. Stopping.")
            backend = service.backend("ibm_kingston"); pubs, info = compiled(backend); sampler = SamplerV2(mode=backend); sampler.options.max_execution_time = 120
            job = sampler.run(pubs, shots=SHOTS); e = {"job": job.job_id(), "machine": backend.name, **info}; print("Job sent:", json.dumps(e), flush=True)
            d[key] = e; OUT.write_text(json.dumps(d, indent=1))
        res = job.result(); u = job.metrics().get("usage", {}); e.update(quantum_seconds=u.get("quantum_seconds", u.get("qpu_charge_time_seconds")), date=str(job.creation_date)[:10])
        e["counts"] = [r.data.meas.get_counts() for r in res]
    else: key = "ideal" if a.ideal else "noise_model"; e = simulate(a.ideal)
    d[key] = e; OUT.write_text(json.dumps(d, indent=1)); report(e, key)


if __name__ == "__main__": main()
