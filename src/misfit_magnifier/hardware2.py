"""The misfit magnifier on three qubits of ibm_kingston: second attempt.

The first attempt (hardware.py, job dcqhmj60csbc73fi9s1g) missed its main criterion: 7.1e-5 against 5.83e-5. A systematic error
of about 2.6e-5 survived the calibration, and only 84% of the runs were clean.

Plan, fixed and committed before any job of this attempt
--------------------------------------------------------
Same source, same estimate and same score as in hardware.py. What changes:
  * Gates and readout are randomized (Pauli twirling, 50 random versions of 100 shots for every circuit), so that consistent gate
    errors act like random ones, which the calibration can remove.
  * The qubits are chosen by a scouting job, and both versions, m = 1 and m = 3, use the same three.
  * More repeats and more calibration.

Scouting job, at most 40 s: the six lines of three qubits with the smallest expected error, no two sharing a qubit. On each, the
m = 3 circuit with the misfit switched off and no Hadamards, 5,000 shots. The line with the largest share of runs that return to
zero is used. If that share is below 0.90, the attempt stops and is reported as stopped. The source is never run here.

Main job, at most 200 s, 108 interleaved circuits of 5,000 shots:
  m = 3   16 repeats of 30,000 uses of the source (10,000 shots)       m = 1   8 repeats of 30,000 uses (30,000 shots)
  calibration for each m: 60,000 shots with the misfit switched off, and 10,000 without the Hadamards.

Criteria, as in the first attempt
  1  main: the mean score at m = 3 is below 7/(4 x 30000) = 5.83e-5 with a one-sided 95% margin (t with 15 degrees of freedom).
  2  the mean score at m = 3 is below the mean score at m = 1, where the best of three analyses counts for m = 1.
  3  the angle seen at m = 3 is between 2.5 and 3.5 times the angle seen at m = 1.
The result is reported as the second attempt, next to the first, whatever it is.

Rehearsal (rehearse2.py, results/rehearse2.txt). Small consistent gate errors reproduce the first attempt: 85% clean runs and a
systematic error of about 2.4e-5. Randomizing the gates brings it to about 1.2e-5 at 85% clean runs and 4.5e-6 at 90%. All three
criteria then hold in 50% of simulated attempts at 85% clean runs, 72% to 88% at 90%, and 98% at 92%.
As before, success would not show a gain for ordinary data, and the calibration needs a source whose misfit can be switched off.

  python hardware2.py --scout      choose the qubits (free Open Plan only)
  python hardware2.py --real       the main job, once, on the chosen qubits
  python hardware2.py --job ID     fetch the finished main job again
  python hardware2.py --report     scores from the saved counts (NumPy only)
"""
import argparse, json, pathlib, sys
import numpy as np
from hardware import FLAT, LIMIT, SHOTS, angle, estimate, target

OUT = pathlib.Path(__file__).with_name("results") / "hardware2.json"
BLOCKS = {"source3": 32, "null3": 12, "source1": 48, "null1": 12, "zero3": 2, "zero1": 2}
REPS = {3: 16, 1: 8}
ORDER = [k for _, k in sorted(((i + .5) / n, k) for k, n in BLOCKS.items() for i in range(n))]
KEEP = .90


def analyse(b, d):
    """b: kind -> array (circuits, 8) of counts in time order."""
    f = {k: v / v.sum(1, keepdims=True) for k, v in b.items()}; o = {}
    for m, reps in REPS.items():
        r = f[f"source{m}"].reshape(reps, -1, 8).mean(1); c0 = f[f"null{m}"].mean(0); F = f[f"zero{m}"].mean(0)[0]
        o[m] = {"F": F, "angle": angle(r.mean(0), c0, F)[0], "mean": estimate(r.mean(0), c0, F, m),
                "scores": {k: np.array([np.sum((estimate(x, *a, m) - d) ** 2) for x in r]) for k, a in (("calibrated", (c0, F)), ("F only", (FLAT, F)), ("none", (FLAT, 1.)))}}
    s = o[3]["scores"]["calibrated"]; up = s.mean() + 1.753 * s.std(ddof=1) / 16 ** .5; plain = min(v.mean() for v in o[1]["scores"].values()); ratio = o[3]["angle"] / o[1]["angle"]
    return o, up, plain, ratio, (up < LIMIT, s.mean() < plain, 2.5 < ratio < 3.5)


def blocks_of(counts):
    b = {k: [] for k in BLOCKS}
    for k, c in zip(ORDER, counts, strict=True): b[k].append([c.get(format(i, "03b"), 0) for i in range(8)])
    return {k: np.array(v, float) for k, v in b.items()}


def report(d):
    if "scout" in d: print("scouting job", d["scout"]["job"], f"({d['scout'].get('quantum_seconds')} s):", ", ".join(f"{q} {F:.3f}" for q, F in zip(d["scout"]["lines"], d["scout"]["clean"])))
    if "counts" not in d.get("real", {}): return
    e, t = d["real"], target(); o, up, plain, ratio, ok = analyse(blocks_of(e["counts"]), t); say = lambda x: "met" if x else "NOT met"
    print("second attempt: " + ", ".join(f"{k} {e[k]}" for k in ("machine", "job", "quantum_seconds", "date", "two_qubit_gates", "qubits")))
    for m in (1, 3): print(f"  m = {m}: clean runs {o[m]['F']:.3f}, mean score " + ", ".join(f"{k} {v.mean():.2e}" for k, v in o[m]["scores"].items()) + "   repeats " + " ".join(f"{v:.1e}" for v in o[m]["scores"]["calibrated"]))
    s = o[3]["scores"]["calibrated"].mean()
    print(f"  criterion 1  m = 3: {s:.2e}, 95% upper bound {up:.2e}, limit for separate copies {LIMIT:.2e}   {say(ok[0])}")
    print(f"  criterion 2  m = 3: {s:.2e}, m = 1 at its best {plain:.2e}   {say(ok[1])}")
    print(f"  criterion 3  angle at m = 3 over angle at m = 1: {ratio:.2f}   {say(ok[2])}")
    print("  misfit   " + " ".join(f"{x:7.4f}" for x in t))
    for m in (1, 3): print(f"  m = {m}    " + " ".join(f"{x:7.4f}" for x in o[m]["mean"]) + "   all repeats together")


def cost(t, backend):
    return sum((backend.target[g.operation.name][tuple(t.find_bit(b).index for b in g.qubits)].error or 0) for g in t.data if g.operation.name in ("cz", "sx", "x", "rzz", "measure"))


def compiled(backend, line, m, flat, seeds=3):
    import itertools
    from qiskit import transpile
    from qiskit.circuit import Parameter
    from circ import circuit
    c = circuit(m, tpl=Parameter("z"), flat=flat)
    return min((transpile(c, backend, optimization_level=3, seed_transpiler=s, initial_layout=list(p)) for p in itertools.permutations(line) for s in range(seeds)), key=lambda t: cost(t, backend))


def lines(backend, n=6):
    """Lines a-b-c with the smallest expected error, no two sharing a qubit."""
    t = backend.target; nb = {}
    for a, b in t["cz"]: nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)
    cz = lambda a, b: min((t["cz"][p].error if t["cz"][p].error is not None else 1.) for p in ((a, b), (b, a)) if p in t["cz"]); ro = lambda q: t["measure"][(q,)].error or 1.
    al = sorted((16 * cz(a, b) + 16 * cz(b, c) + ro(a) + ro(b) + ro(c), (a, b, c)) for b in nb for a in nb[b] for c in nb[b] if a < c); out, used = [], set()
    for _, l in al:
        if not used & set(l): out.append(l); used |= set(l)
        if len(out) == n: return out


def session(cap):
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    service = QiskitRuntimeService(name="droplet-open"); act = service.active_instance()
    if [i["plan"] for i in service.instances() if i["crn"] == act] != ["open"]: sys.exit("Not on the free Open Plan. Stopping.")
    backend = service.backend("ibm_kingston"); s = SamplerV2(mode=backend); s.options.max_execution_time = cap; w = s.options.twirling
    w.enable_gates = True; w.enable_measure = True; w.num_randomizations = 50; w.shots_per_randomization = 100
    return service, backend, s


def finish(job, e):
    res = job.result(); u = job.metrics().get("usage", {}); e.update(quantum_seconds=u.get("quantum_seconds", u.get("qpu_charge_time_seconds")), date=str(job.creation_date)[:10])
    e["counts"] = [r.data.meas.get_counts() for r in res]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); [ap.add_argument(f, action="store_true") for f in ("--scout", "--real", "--report")]; a = ap.parse_args()
    d = json.loads(OUT.read_text()) if OUT.exists() else {}; save = lambda: OUT.write_text(json.dumps(d, indent=1))
    if a.scout:
        if "scout" in d: sys.exit("The scouting job was already sent. Stopping.")
        _, backend, s = session(40); L = lines(backend); pubs = [(compiled(backend, l, 3, False), [0.]) for l in L]
        job = s.run(pubs, shots=SHOTS); d["scout"] = {"job": job.job_id(), "machine": backend.name, "lines": [list(l) for l in L]}; save(); print("Job sent:", d["scout"], flush=True)
        finish(job, d["scout"]); d["scout"]["clean"] = [c.get("000", 0) / sum(c.values()) for c in d["scout"]["counts"]]; save()
    elif a.real or a.job:
        service, backend, s = session(200)
        if a.job: job = service.job(a.job)
        else:
            if "real" in d: sys.exit("The main job was already sent. Stopping.")
            if max(d["scout"]["clean"]) < KEEP: sys.exit("No line of qubits is clean enough. The attempt stops here.")
            line = d["scout"]["lines"][int(np.argmax(d["scout"]["clean"]))]; c = {(k, m): compiled(backend, line, m, k == "flat") for k in ("flat", "zero") for m in (1, 3)}
            pubs = [(c["zero" if k[:-1] == "zero" else "flat", int(k[-1])], [float(k[:-1] == "source")]) for k in ORDER]
            job = s.run(pubs, shots=SHOTS); d["real"] = {"job": job.job_id(), "machine": backend.name, "qubits": line, "two_qubit_gates": {f"m={m}": int(sum(g.operation.num_qubits == 2 for g in c["flat", m].data)) for m in (1, 3)}}
            save(); print("Job sent:", d["real"], flush=True)
        finish(job, d["real"]); save()
    report(d)


if __name__ == "__main__": main()
