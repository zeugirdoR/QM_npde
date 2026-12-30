"""After the blind test, not part of its plan: how solid is the result? Uses the saved counts (NumPy and SciPy)."""
import json
import numpy as np
from scipy import stats
from hardware import FLAT, LIMIT, estimate
from hardware3 import N, OUT, PLAIN, estimates, score
from selfcal import truth
rng = np.random.default_rng(1); d = json.loads(OUT.read_text()); c = {k: np.array(v, float) for k, v in d["real"]["counts"].items()}; D = np.array([truth(t) for t in d["sources"]]); est = d["estimates"]; r = score(c, est, D); s = r["scores"]; R = np.array(est["magnified"]) - D
se = s.std(ddof=1) / N ** .5; print(f"chance of a mean score this low if the true one were at the limit: {stats.t.sf((LIMIT - s.mean()) / se, N - 1):.2g}; {np.sum(s < LIMIT)} of {N} sources below the limit; without the best 3 sources the mean is {np.sort(s)[3:].mean():.2e}")
E0 = np.array(est["magnified"]); noise = np.zeros(N); B = 400
for _ in range(B):
    x = estimates({k: np.array([rng.multinomial(int(v.sum()), v / v.sum()) for v in c[k]], float) for k in ("flat3", "bare3")}); noise += np.sum((np.array(x["magnified"]) - E0) ** 2, 1) / B
print(f"expected from the finite number of runs {noise.mean():.2e}, seen {s.mean():.2e}, so about {s.mean() - noise.mean():.1e} +- {se:.1e} is systematic")
m = R.mean(0); z = m / (R.std(0, ddof=1) / N ** .5); print(f"part common to all sources: {m @ m - R.var(0, ddof=1).sum() / N:.1e}; by direction, in standard errors: " + " ".join(f"{x:.1f}" for x in z))
th = np.arcsin(np.linalg.norm(D, axis=1)); k = stats.spearmanr(th, s); print(f"does the error grow with the misfit? rank correlation {k.statistic:.2f}, chance {k.pvalue:.2f}")
f = c["flat3"] / c["flat3"].sum(1, keepdims=True); best = min(np.arange(.8, 1, .005), key=lambda F: np.mean([np.sum((estimate(x, FLAT, F, 3) - y) ** 2) for x, y in zip(f, D)])); print(f"contrast from the bare runs: mean {np.mean(est['contrast']):.3f}; the single contrast that would have been best, known only afterwards: {best:.3f}, mean score {np.mean([np.sum((estimate(x, FLAT, best, 3) - y) ** 2) for x, y in zip(f, D)]):.2e}")
g = c["flat1"] / c["flat1"].sum(1, keepdims=True); n1 = np.mean([np.sum((estimate(rng.multinomial(30000, p) / 30000, FLAT, 1., 1) - estimate(p, FLAT, 1., 1)) ** 2) for p in g for _ in range(500)]); w = stats.ttest_rel(s[:PLAIN], r["plain"], alternative="less")
print("plain sampling, first 4 sources / 1e-5: " + " ".join(f"{1e5 * x:.1f}" for x in r["plain"]) + f"; expected from the runs alone {n1:.1e}; magnified below it by chance {w.pvalue:.2f} (4 pairs). All 24 magnified against what plain sampling's own noise gives: {n1 / s.mean():.2f} times less")
