"""After the second blind test, not part of its plan: how solid is the result, and which change removed the shift? Saved counts, NumPy and SciPy."""
import json
import numpy as np
from scipy import stats
from balanced import combine
from hardware import LIMIT
from hardware4 import N, OUT, SETS, estimates, shared
from selfcal import contrast, truth
rng = np.random.default_rng(1); d = json.loads(OUT.read_text()); c = {k: np.array(v, float) for k, v in d["real"]["counts"].items()}; D = np.array([truth(t) for t in d["sources"]]); E = np.array(d["estimates"]["balanced"]); R = E - D; s = np.sum(R ** 2, 1); se = s.std(ddof=1) / N ** .5
print(f"mean score {s.mean():.2e} +- {se:.1e}, {s.mean() / LIMIT:.2f} of the limit; chance of a mean this low if the true one were at the limit {stats.t.sf((LIMIT - s.mean()) / se, N - 1):.1g}; {np.sum(s < LIMIT)} of {N} sources below the limit")
B, noise = 200, 0.
for _ in range(B): x = estimates({k: np.array([[rng.multinomial(int(u.sum()), u / u.sum()) for u in v] for v in c[k]], float) for k in c}); noise += np.mean(np.sum((np.array(x["balanced"]) - E) ** 2, 1)) / B
print(f"expected from the finite number of runs {noise:.2e}, so {s.mean() - noise:.1e} +- {se:.1e} is left for systematic errors")
f = {k: v / v.sum(2, keepdims=True) for k, v in c.items()}; e = {g: np.array([[combine([x], [y]) for x, y in zip(a, b)] for a, b in zip(f["flat" + g], f["bare" + g])]) for g in "+-"}
for l in range(SETS):
    a, b = e["+"][:, l] - D, -e["-"][:, l] - D; h = (a + b) / 2; F = np.mean([contrast(x, y[0]) for g in "+-" for x, y in zip(f["flat" + g][:, l], f["bare" + g][:, l])]); w = lambda R: R.mean(0) / (R.std(0, ddof=1) / N ** .5)
    print(f"set {d['real']['sets'][l]}: contrast {F:.3f}, squared shared shift: ordinary {shared(a):.1e}, swapped {shared(b):.1e}, balanced {shared(h):.1e} (noise about {np.sqrt(2 / 7) * a.var(0, ddof=1).sum() / N:.0e}, balanced {np.sqrt(2 / 7) * h.var(0, ddof=1).sum() / N:.0e}); ordinary by direction in standard errors " + " ".join(f"{x:.1f}" for x in w(a)))
o = np.array([[shared(e[g][:, l] * (1 if g == "+" else -1) - D) for l in range(SETS)] for g in "+-"]); u = np.array([[(e[g][:, l] * (1 if g == "+" else -1) - D).var(0, ddof=1).sum() / N for l in range(SETS)] for g in "+-"])
print(f"average over the sets: ordinary {o[0].mean():.1e} +- {np.sqrt(2 / 7) * u[0].mean() / 2:.1e}, swapped {o[1].mean():.1e} +- {np.sqrt(2 / 7) * u[1].mean() / 2:.1e}; the first blind test had 9.3e-06 on its one set")
k = stats.spearmanr(np.linalg.norm(D, axis=1), s); print(f"does the error grow with the misfit? rank correlation {k.statistic:.2f}, chance {k.pvalue:.2f}")
