"""After the hardware run, not part of the plan: where did the error at m = 3 come from? Uses the saved counts (NumPy only)."""
import json
import numpy as np
from hardware import BLOCKS, FLAT, LIMIT, OUT, SHOTS, USES, blocks_of, estimate, target
rng = np.random.default_rng(1); d = target(); b = blocks_of(json.loads(OUT.read_text())["real"]["counts"]); p = {k: v.sum(0) / v.sum() for k, v in b.items()}
def draw(k, n): return rng.multinomial(n, p[k]) / n
for m, reps in ((1, 2), (3, 10)):
    e = estimate(p[f"source{m}"], p[f"null{m}"], p[f"zero{m}"][0], m); n = USES // m; cal = BLOCKS[f"null{m}"] * SHOTS
    shot = np.mean([np.sum((estimate(draw(f"source{m}", n), p[f"null{m}"], p[f"zero{m}"][0], m) - e) ** 2) for _ in range(3000)])
    calib = np.mean([np.sum((estimate(p[f"source{m}"], draw(f"null{m}", cal), draw(f"zero{m}", 2 * SHOTS)[0], m) - e) ** 2) for _ in range(3000)])
    pooled = np.array([estimate(draw(f"source{m}", n * reps), draw(f"null{m}", cal), draw(f"zero{m}", 2 * SHOTS)[0], m) - e for _ in range(3000)])
    dev = np.sum((e - d) ** 2); chance = np.mean(np.sum(pooled ** 2, 1) >= dev)
    r = b[f"source{m}"].reshape(reps, -1, 8).sum(1); r = r / r.sum(1, keepdims=True); s = np.array([estimate(x, p[f"null{m}"], p[f"zero{m}"][0], m) for x in r])
    print(f"m = {m}: expected per repeat from shots {shot:.1e}, from calibration shots {calib:.1e}; seen scatter between repeats {s.var(0, ddof=1).sum():.1e}")
    print(f"       all repeats together against the design: {dev:.1e}, of which noise explains {np.sum(pooled**2,1).mean():.1e} (chance of this much or more from noise {chance:.3f}); z by direction " + " ".join(f"{z:.1f}" for z in (e - d) / pooled.std(0)))
# drift of the calibration and of the source during the job
for k in ("null3", "source3", "null1", "source1"):
    f = b[k]; t = f.sum(0) / f.sum(); x2 = ((f - SHOTS * t) ** 2 / (SHOTS * t)).sum(); df = (len(f) - 1) * 7; print(f"{k}: change between circuits, chi2 {x2:.0f} for {df} degrees of freedom")
