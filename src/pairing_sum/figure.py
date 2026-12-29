"""Figure for studies/pairing_sum.pdf, from results/hardware.json (NumPy and Matplotlib only)."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hardware import X, XS, exact, OUT
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#405868", "pdf.fonttype": 42})
c = json.loads(OUT.read_text())["real"]["counts"]; A, B, C = exact(); n = np.array([sum(k.values()) for k in c])
a = np.array([k.get("1111", 0) for k in c]) / n; b = np.array([sum(v for s, v in k.items() if s[-1] == "1") for k in c]) / n
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.55), width_ratios=[3, 3, 1.5], constrained_layout=True)
for x, own, got, col, title in ((ax[0], A, a[:13], "#A54D22", "Keep only shots where all read 1"), (ax[1], B, b[:13], "#006F69", "Keep every shot, read the query only")):
    x.plot(XS, own / own.sum(), color=col, lw=1.4, label="exact circuit"); e = np.sqrt(got * (1 - got) / n[:13]) / got.sum()
    x.errorbar(XS, got / got.sum(), e, fmt="o", ms=4, color="#172F42", lw=1, label="ibm_kingston"); x.plot(X, [-.012] * 3, "^", color="#405868", ms=6, clip_on=False, label="observations")
    x.set_title(title, fontsize=9, loc="left"); x.set_xlabel("query x"); x.set_ylim(-.02, .36); x.set_xticks(range(-3, 4))
ax[0].set_ylabel("share of the curve"); ax[0].legend(frameon=False, fontsize=8, loc="upper left")
ax[2].bar([0, 1], a[13:], .6, color=["#A54D22", "#B6C8CB"], yerr=np.sqrt(a[13:] * (1 - a[13:]) / n[13:]), error_kw=dict(lw=1)); ax[2].plot([0, 1], C, "_", ms=24, mew=1.6, color="#172F42", label="exact")
ax[2].set_xticks([0, 1], ["all\nsigns +", "one sign\nreversed"]); ax[2].set_title("Interference test", fontsize=9, loc="left"); ax[2].set_ylabel("rate of 1111"); ax[2].set_ylim(0, .045); ax[2].legend(frameon=False, fontsize=8, loc="upper right")
out = pathlib.Path(__file__).resolve().parents[2] / "studies"; fig.savefig(out / "pairing_sum_hardware.pdf"); fig.savefig(out / "pairing_sum_hardware.png", dpi=170)
