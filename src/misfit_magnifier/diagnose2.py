"""After the second hardware attempt, not part of its plan: how solid is the result? Uses the saved counts (NumPy and SciPy)."""
import json
import numpy as np
from scipy import stats
from hardware import FLAT, LIMIT, SHOTS, USES, estimate, target
from hardware2 import BLOCKS, OUT, REPS, blocks_of
rng = np.random.default_rng(1); d = target(); b = blocks_of(json.loads(OUT.read_text())["real"]["counts"]); p = {k: v.sum(0) / v.sum() for k, v in b.items()}; S = {}
def draw(k, n): return rng.multinomial(n, p[k]) / n
for m, reps in sorted(REPS.items()):          # m = 3 last: left and dev are used below
    n, cal = USES // m, BLOCKS[f"null{m}"] * SHOTS; c0, F = p[f"null{m}"], p[f"zero{m}"][0]; r = b[f"source{m}"].reshape(reps, -1, 8).sum(1); r /= r.sum(1, keepdims=True)
    S[m] = {k: np.array([np.sum((estimate(x, *a, m) - d) ** 2) for x in r]) for k, a in (("calibrated", (c0, F)), ("F only", (FLAT, F)), ("none", (FLAT, 1.)))}
    e = estimate(p[f"source{m}"], c0, F, m); dev = np.sum((e - d) ** 2)
    shot = np.mean([np.sum((estimate(draw(f"source{m}", n), c0, F, m) - e) ** 2) for _ in range(3000)]); calib = np.mean([np.sum((estimate(p[f"source{m}"], draw(f"null{m}", cal), draw(f"zero{m}", 2 * SHOTS)[0], m) - e) ** 2) for _ in range(3000)])
    left = dev - shot / reps - calib; print(f"m = {m}: per repeat, shots {shot:.1e}, calibration {calib:.1e}, systematic error left {left:.1e}; sum {shot + calib + max(left, 0):.1e}, seen {S[m]['calibrated'].mean():.1e}")
for k, s in S[3].items():
    se = s.std(ddof=1) / 4; t = (LIMIT - s.mean()) / se; print(f"m = 3, {k}: mean {s.mean():.2e}, 95% upper bound {s.mean() + 1.753 * se:.2e}, chance of a mean this low if the true one were at the limit {stats.t.sf(t, 15):.2g}")
for k, s in S[1].items(): w = stats.ttest_ind(S[3]["calibrated"], s, equal_var=False, alternative="less"); print(f"m = 3 calibrated against m = 1 {k} ({s.mean():.2e}): ratio {s.mean() / S[3]['calibrated'].mean():.2f}, one-sided p {w.pvalue:.3f}")
# would it repeat? New attempts with this chip's calibration, clean fraction and systematic error (its size taken without the noise), all counts drawn anew
W = np.array([[(-1) ** bin(i & j).count("1") for j in range(8)] for i in range(8)]) / 8 ** .5; c0, F = p["null3"], p["zero3"][0]; e = estimate(p["source3"], c0, F, 3); g = d + (e - d) * (left / dev) ** .5
th = np.arcsin(np.linalg.norm(g)); q = (W @ np.r_[np.cos(3 * th), np.sin(3 * th) * g / np.sin(th)]) ** 2; law = c0 * (1 + F * (8 * q - 1)); law /= law.sum(); B = []
for _ in range(4000):
    c, f = draw("null3", 60000), draw("zero3", 2 * SHOTS)[0]; s = np.array([np.sum((estimate(x / 10000, c, f, 3) - d) ** 2) for x in rng.multinomial(10000, law, 16)]); B.append((s.mean(), s.mean() + 1.753 * s.std(ddof=1) / 4))
B = np.array(B); print(f"new attempts on the same chip state: mean score {B[:, 0].mean():.2e}, 90% range {np.quantile(B[:, 0], .05):.2e} to {np.quantile(B[:, 0], .95):.2e}, mean below the limit in {np.mean(B[:, 0] < LIMIT):.2f}, criterion 1 met in {np.mean(B[:, 1] < LIMIT):.2f}")
for k in ("null3", "source3", "null1", "source1"): f = b[k]; t = f.sum(0) / f.sum(); x2 = ((f - SHOTS * t) ** 2 / (SHOTS * t)).sum(); df = (len(f) - 1) * 7; print(f"{k}: change between circuits, chi2 {x2:.0f} for {df} degrees of freedom, chance {stats.chi2.sf(x2, df):.2g}")
