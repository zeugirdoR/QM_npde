"""What if both sides know the family of the sources? Written after the two blind tests.

The criteria use 7/(4N), the limit for unbiased estimates of seven free amplitudes. The sources of the blind tests have only five free
numbers, drawn in a known way. Somebody who knows this can do better with separate copies too, so here both sides are told.
  separate copies   for large N the best measurement on N copies gives the seven amplitudes plus normal noise of variance 1/(4N) each
  magnifier         the saved estimates of the blind tests, with the noise that their number of runs gives (diagnose3.py, diagnose4.py)
Two uses of the knowledge: `family` takes the member of the family nearest to the seven numbers, `family and draw` the posterior mean
under the way the sources were drawn. The second is the best possible on average, biased estimates included.

  python informed.py SEED SOURCES      simulated separate copies and simulated magnifier, on SOURCES new sources
  python informed.py saved             the saved estimates of both blind tests
"""
import json, pathlib, sys
import numpy as np
from hardware import LIMIT
from selfcal import FIT
RES = pathlib.Path(__file__).with_name("results"); RUNS = {"hardware3": 2.94e-5, "hardware4": 2.96e-5}      # expected from the runs alone
BOX = np.array([.04, .04, .04, .15, .15])


def amplitudes(t):
    """selfcal.truth for many sources at once: (n, 5) -> (n, 7)."""
    v = np.zeros((len(t), 2, 2, 2)); v[:, 0, 0, 0] = 1                      # axes: source, qubit 2, qubit 1, qubit 0
    def ry(v, x, q):
        a, b = np.take(v, 0, 3 - q), np.take(v, 1, 3 - q); x = np.broadcast_to(x, len(t))[:, None, None] / 2; c, s = np.cos(x), np.sin(x)
        return np.stack([c * a - s * b, s * a + c * b], 3 - q)
    def cx(v, a, b): w = v.copy(); i = [slice(None)] * 4; i[3 - a] = 1; w[tuple(i)] = np.flip(v, 3 - b)[tuple(i)]; return w
    for q in range(3): v = ry(v, FIT[q] + t[:, q], q)
    for q in range(2): v = cx(ry(cx(v, q, q + 1), t[:, 3 + q], q), q, q + 1)
    for q in range(3): v = ry(v, -FIT[q], q)
    v = v.reshape(len(t), 8); return v[:, 1:] * np.sign(v[:, :1])


def draws(n, rng):
    t = rng.uniform(-1, 1, (int(1.4 * n), 5)) * BOX; d = amplitudes(t); k = np.arcsin(np.linalg.norm(d, axis=1)) <= .115; return t[k][:n], d[k][:n]


def informed(x, var, bank):
    """Both estimates from the seven numbers x with noise var each. bank: many draws of the family."""
    r = np.sum((bank[1] - x.astype("f4")) ** 2, 1); w = np.exp(-(r - r.min()) / (2 * var)); near = bank[0][r.argmin()].astype(float)
    for _ in range(6): J = np.stack([(amplitudes((near + 1e-5 * e)[None])[0] - amplitudes((near - 1e-5 * e)[None])[0]) / 2e-5 for e in np.eye(5)], 1); near = near + np.linalg.lstsq(J, x - amplitudes(near[None])[0], rcond=None)[0]
    return amplitudes(near[None])[0], w @ bank[1] / w.sum(), w.sum() ** 2 / (w @ w)


def main():
    rng = np.random.default_rng(0 if sys.argv[1] == "saved" else int(sys.argv[1])); b = draws(3_000_000, rng); bank = b[0].astype("f4"), b[1].astype("f4")
    if sys.argv[1] == "saved":
        for f, k in (("hardware3", "magnified"), ("hardware4", "balanced")):
            d = json.loads((RES / f"{f}.json").read_text()); D = amplitudes(np.array(d["sources"])); E = np.array(d["estimates"][k]); o = [informed(x, RUNS[f] / 7, bank) for x in E]
            print(f"{f}: smallest effective number of draws {min(x[2] for x in o):.0f}")
            for name, e in (("nothing known", E), ("family", np.array([x[0] for x in o])), ("family and draw", np.array([x[1] for x in o]))):
                s = np.sum((e - D) ** 2, 1); se = s.std(ddof=1) / len(s) ** .5; print(f"  {name:16s} mean squared error {s.mean():.2e}, one-sided 95% upper bound {s.mean() + 1.714 * se:.2e}")
        return
    T, D = draws(int(sys.argv[2]), rng); o = []
    for d in D:
        for var in (LIMIT / 7, RUNS["hardware4"] / 7): x = d + rng.normal(0, var ** .5, 7); a, p, n = informed(x, var, bank); o += [np.sum((x - d) ** 2), np.sum((a - d) ** 2), np.sum((p - d) ** 2), n]
    for r in np.reshape(o, (-1, 8)): print(" ".join("%.6g" % x for x in r))


if __name__ == "__main__": main()
