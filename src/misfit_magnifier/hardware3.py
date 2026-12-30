"""Blind test of the misfit magnifier on ibm_kingston, with a calibration that leaves the source alone.

Plan, fixed and committed before any job of this test
-----------------------------------------------------
Sources: 24, drawn at random by --seal from the family in selfcal.py (three shifts within 0.04, two links within 0.15), redrawn
while the angle of the misfit is above 0.115. They are kept in a file outside the repository, and nobody looks at them before the
estimates are saved. The fingerprint (SHA-256, salted) of that file is in results/hardware3.json and is committed with this plan.

Every source is measured once, at m = 3, with 30,000 uses in all: 9,000 runs, and 1,000 bare runs without the last Hadamards, from
which the contrast is computed (selfcal.py). There is no other calibration, and no source with its misfit switched off.
For comparison the first 4 sources are also measured by plain sampling, m = 1, with 30,000 uses each.

Scouting job, at most 40 s: six lines of three qubits, chosen as in hardware2.py. On each, 5,000 runs of a public source, forwards
and backwards, which should return to 000. The line that returns most often is used. If that is below 0.88 the test stops.
Main job, at most 160 s: 360,000 runs in blocks of 500, interleaved, gates and readout randomized (10 versions of 50 runs a block).

The score of a source is the squared error of its seven estimated amplitudes.
Criteria
  1  main: the mean score of the 24 sources is below 7/(4 x 30000) = 5.83e-5 with a one-sided 95% margin (t with 23 degrees of
     freedom). The sources and the calibrations are all different, so the margin covers both.
  2  on the first 4 sources the mean score is below that of plain sampling. Plain sampling is corrected by the one contrast that
     suits it best, chosen after opening the sources.
  3  the scale is right without help: the regression slope of all 168 estimated amplitudes on the true ones is within 0.95 to 1.05.
The result is reported whatever it is, next to the two earlier tests.
Rehearsal (results/rehearse3.txt): all three criteria hold in 95% of simulated tests. With an extra fixed error on every source of
squared size 5e-6, 1e-5 or 1.6e-5 they hold in 91%, 71% and 40%. The second test left about 1.6e-5 with its own calibration.
Success would show that the gain does not need a source whose misfit can be switched off. The sources are still small circuits that
we can run backwards. It would not show a gain for ordinary data.

  python hardware3.py --rehearse SEED N X   N simulated tests with an extra fixed error of squared size X on every source (NumPy)
  python hardware3.py --seal                draw the sources, once
  python hardware3.py --scout | --real      the two jobs, once each (free Open Plan only)
  python hardware3.py --job ID              fetch the finished main job again
  python hardware3.py --estimate            save the estimates, from the counts alone
  python hardware3.py --open                check the fingerprint, open the sources and score
  python hardware3.py --report              the scores again (NumPy only)
"""
import argparse, hashlib, json, pathlib, secrets, sys
import numpy as np
from hardware import FLAT, LIMIT, estimate
from selfcal import contrast, source, truth

OUT = pathlib.Path(__file__).with_name("results") / "hardware3.json"
SECRET = pathlib.Path.home() / ".misfit_magnifier_sources.json"
N, PLAIN, SHOTS, KEEP = 24, 4, 500, .88
BLOCKS = {"flat3": 18, "bare3": 2, "flat1": 60}                    # blocks of 500 runs per source
ORDER = [k for _, k in sorted(((i + .5) / n, k) for k, n in BLOCKS.items() for i in range(n))]
PUBLIC = [.03, -.025, .035, .12, -.10]                             # the source of the first two tests, for scouting


def estimates(c):
    """c: kind -> counts (sources, 8). Uses nothing but the counts."""
    f = {k: v / v.sum(1, keepdims=True) for k, v in c.items()}; F = [contrast(x, b[0]) for x, b in zip(f["flat3"], f["bare3"])]
    return {"contrast": [float(x) for x in F], "magnified": [estimate(x, FLAT, y, 3).tolist() for x, y in zip(f["flat3"], F)]}


def score(c, est, D):
    """D: true amplitudes (24, 7)."""
    E = np.array(est["magnified"]); s = np.sum((E - D) ** 2, 1); up = s.mean() + 1.714 * s.std(ddof=1) / N ** .5; f = c["flat1"] / c["flat1"].sum(1, keepdims=True)
    P = min((np.array([np.sum((estimate(x, FLAT, F, 1) - d) ** 2) for x, d in zip(f, D)]) for F in np.arange(.8, 1.0001, .005)), key=np.mean); slope = np.sum(E * D) / np.sum(D * D)
    g = c["flat3"] / c["flat3"].sum(1, keepdims=True); raw = np.array([estimate(x, FLAT, 1., 3) for x in g])
    return {"scores": s, "up": up, "plain": P, "slope": slope, "raw": np.sum((raw - D) ** 2, 1), "raw slope": np.sum(raw * D) / np.sum(D * D), "met": (up < LIMIT, s[:PLAIN].mean() < P.mean(), .95 < slope < 1.05)}


def report(d):
    if "scout" in d: print("scouting job", d["scout"]["job"], f"({d['scout'].get('quantum_seconds')} s):", ", ".join(f"{q} {F:.3f}" for q, F in zip(d["scout"]["lines"], d["scout"].get("clean", []))))
    if "sources" not in d: return
    e = d["real"]; D = np.array([truth(t) for t in d["sources"]]); r = score({k: np.array(v, float) for k, v in e["counts"].items()}, d["estimates"], D); say = lambda x: "met" if x else "NOT met"
    print("blind test: " + ", ".join(f"{k} {e[k]}" for k in ("machine", "job", "quantum_seconds", "date", "two_qubit_gates", "qubits")))
    print("  true angles   " + " ".join(f"{np.arcsin(np.linalg.norm(x)):.3f}" for x in D)); print("  contrasts     " + " ".join(f"{x:.3f}" for x in d["estimates"]["contrast"])); print("  scores / 1e-5 " + " ".join(f"{1e5 * x:.1f}" for x in r["scores"]))
    print(f"  criterion 1  mean score {r['scores'].mean():.2e}, 95% upper bound {r['up']:.2e}, limit for separate copies {LIMIT:.2e}   {say(r['met'][0])}")
    print(f"  criterion 2  first {PLAIN} sources: magnified {r['scores'][:PLAIN].mean():.2e}, plain sampling at its best {r['plain'].mean():.2e}   {say(r['met'][1])}")
    print(f"  criterion 3  slope of the estimates on the truth {r['slope']:.3f}   {say(r['met'][2])}")
    print(f"  for comparison, magnified without calibration: mean score {r['raw'].mean():.2e}, slope {r['raw slope']:.3f}")


def draw(rng):
    t = source(rng)
    while np.arcsin(np.linalg.norm(truth(t))) > .115: t = source(rng)
    return t


def rehearse(seed, n, x):
    from selfcal import chip, law, templates
    T, rng = templates(), np.random.default_rng(seed)
    for i in range(n):
        ch = chip(("even", "uneven")[i % 2], rng); S = [draw(rng) for _ in range(N)]; D = np.array([truth(t) for t in S]); c = {k: [] for k in BLOCKS}
        for j, t in enumerate(S):
            for k in BLOCKS:
                if k == "flat1" and j >= PLAIN: continue
                L = law(T[k], t, ch, rng, 10 * BLOCKS[k]); c[k].append(sum(rng.multinomial(50, p) for p in L))
        est = estimates({k: np.array(v, float) for k, v in c.items()}); u = rng.standard_normal((N, 7)); est["magnified"] = (np.array(est["magnified"]) + u * x ** .5 / np.linalg.norm(u, axis=1, keepdims=True)).tolist()
        r = score({k: np.array(v, float) for k, v in c.items()}, est, D); print("%.4g %.4g %.4g %.4g %d %d %d" % (r["scores"].mean(), r["up"], r["plain"].mean(), r["slope"], *r["met"]), flush=True)


def session(cap):
    import hardware2
    service, backend, s = hardware2.session(cap); s.options.twirling.num_randomizations = SHOTS // 50; s.options.twirling.shots_per_randomization = 50; return service, backend, s


def usage(job, e): u = job.metrics().get("usage", {}); e.update(quantum_seconds=u.get("quantum_seconds", u.get("qpu_charge_time_seconds")), date=str(job.creation_date)[:10])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job"); ap.add_argument("--rehearse", nargs=3); [ap.add_argument(f, action="store_true") for f in ("--seal", "--scout", "--real", "--estimate", "--open", "--report")]; a = ap.parse_args()
    if a.rehearse: rehearse(int(a.rehearse[0]), int(a.rehearse[1]), float(a.rehearse[2])); return
    d = json.loads(OUT.read_text()) if OUT.exists() else {}; save = lambda: OUT.write_text(json.dumps(d, indent=1)); finger = lambda: hashlib.sha256(SECRET.read_bytes()).hexdigest()
    if a.seal:
        if "seal" in d or SECRET.exists(): sys.exit("The sources were already drawn. Stopping.")
        rng = np.random.default_rng(secrets.randbits(128)); SECRET.touch(mode=0o600); SECRET.write_text(json.dumps({"salt": secrets.token_hex(32), "sources": [draw(rng).tolist() for _ in range(N)]})); d["seal"] = finger(); save(); print("sealed:", d["seal"])
    elif a.scout:
        if "scout" in d: sys.exit("The scouting job was already sent. Stopping.")
        from hardware2 import lines
        from selfcal import compiled
        _, backend, s = session(40); L = lines(backend); job = s.run([(compiled(backend, l, "echo3"), [PUBLIC] * 10) for l in L], shots=SHOTS); d["scout"] = {"job": job.job_id(), "machine": backend.name, "lines": [list(l) for l in L]}; save(); print("Job sent:", d["scout"], flush=True)
        res = job.result(); usage(job, d["scout"]); d["scout"]["clean"] = [sum(r.data.meas.get_counts(i).get("000", 0) for i in range(10)) / (10 * SHOTS) for r in res]; save(); report(d)
    elif a.real or a.job:
        from selfcal import compiled
        service, backend, s = session(160)
        if a.job: job = service.job(a.job)
        else:
            if "real" in d: sys.exit("The main job was already sent. Stopping.")
            if finger() != d["seal"]: sys.exit("The sources do not match the committed fingerprint. Stopping.")
            if max(d["scout"]["clean"]) < KEEP: sys.exit("No line of qubits is clean enough. The test stops here.")
            line = d["scout"]["lines"][int(np.argmax(d["scout"]["clean"]))]; S = json.loads(SECRET.read_text())["sources"]; c = {k: compiled(backend, line, k) for k in BLOCKS}
            job = s.run([(c[k], S[:PLAIN] if k == "flat1" else S) for k in ORDER], shots=SHOTS); d["real"] = {"job": job.job_id(), "machine": backend.name, "qubits": line, "two_qubit_gates": {f"m={k[-1]}": int(sum(g.operation.num_qubits == 2 for g in c[k].data)) for k in ("flat1", "flat3")}}
            save(); print("Job sent:", d["real"], flush=True)
        res = job.result(); usage(job, d["real"]); C = {k: np.zeros((PLAIN if k == "flat1" else N, 8), int) for k in BLOCKS}
        for k, r in zip(ORDER, res, strict=True):
            for j in range(len(C[k])): C[k][j] += [r.data.meas.get_counts(j).get(format(i, "03b"), 0) for i in range(8)]
        d["real"]["counts"] = {k: v.tolist() for k, v in C.items()}; save(); print("counts saved,", {k: int(v.sum()) for k, v in C.items()}, d["real"]["quantum_seconds"], "s")
    elif a.estimate: d["estimates"] = estimates({k: np.array(v, float) for k, v in d["real"]["counts"].items()}); save(); print("estimates saved, mean contrast %.3f" % np.mean(d["estimates"]["contrast"]))
    elif a.open:
        if "estimates" not in d: sys.exit("Save the estimates first.")
        if finger() != d["seal"]: sys.exit("The sources do not match the committed fingerprint. Stopping.")
        d.update(json.loads(SECRET.read_text())); save(); report(d)
    else: report(d)


if __name__ == "__main__": main()
