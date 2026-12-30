"""Figure for studies/misfit_magnifier.pdf, from the saved counts (NumPy and Matplotlib only)."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import hardware, hardware2
from hardware import LIMIT, target
from informed import amplitudes
RES = pathlib.Path(__file__).with_name("results"); INK, TEAL, QUIET, WARM = "#172F42", "#006F69", "#405868", "#A54D22"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": QUIET, "axes.edgecolor": QUIET, "pdf.fonttype": 42, "pdf.compression": 9})


def blind(name, key): d = json.loads((RES / name).read_text()); return np.sum((np.array(d["estimates"][key]) - amplitudes(np.array(d["sources"]))) ** 2, 1)


def repeats():
    """Scores of the repeats of the first two tests, from their own analysis."""
    a = json.loads((RES / "hardware.json").read_text())["real"]["counts"]; b = json.loads((RES / "hardware2.json").read_text())["real"]["counts"]
    return [mod.analyse(mod.blocks_of(c), target())[0][3]["scores"]["calibrated"] for mod, c in ((hardware, a), (hardware2, b))]


def main():
    s = repeats() + [blind("hardware3.json", "magnified"), blind("hardware4.json", "balanced")]; t95 = (1.833, 1.753, 1.714, 1.714)
    names = ("First test\n10 repeats, one known source", "Second attempt\n16 repeats, the same source", "First blind test\n24 sealed sources", "Second blind test\n24 sealed sources")
    fig, (g, x) = plt.subplots(1, 2, figsize=(7.1, 2.45), width_ratios=[1, 2.3], constrained_layout=True)
    th = .2; g.set_aspect("equal"); g.axis("off"); g.set_xlim(-.02, 1.03); g.set_ylim(-.16, .9)
    for a, col, lab in ((0, QUIET, "fit"), (th, INK, "source"), (3 * th, TEAL, "after one round")):
        g.annotate("", (np.cos(a), np.sin(a)), (0, 0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0)); g.text(np.cos(a), np.sin(a) + (.035 if a else -.035), lab, va="bottom" if a else "top", ha="right", fontsize=8)
    for r, a, col, lab in ((.42, th, INK, "θ"), (.6, 3 * th, TEAL, "3θ")): z = np.linspace(0, a, 40); g.plot(r * np.cos(z), r * np.sin(z), color=col, lw=1); g.text((r + .03) * np.cos(a * .55), (r + .03) * np.sin(a * .55), lab, va="center", fontsize=8)
    g.set_title("Two reflections triple the angle", fontsize=8.5, loc="left")
    rng = np.random.default_rng(3)
    for i, (v, q) in enumerate(zip(s, t95)):
        y = 3 - i; m = v.mean(); up = m + q * v.std(ddof=1) / len(v) ** .5; print(names[i].split("\n")[0], "%.2e %.2e" % (m, up), len(v))
        x.scatter(1e5 * v, y - .2 + rng.uniform(-.09, .09, len(v)), s=15, color=TEAL, alpha=.45, lw=0); x.plot([1e5 * m, 1e5 * up], [y + .14] * 2, color=INK, lw=2, solid_capstyle="butt"); x.plot(1e5 * m, y + .14, "D", ms=5.5, color=INK); over = m > LIMIT; x.text(1e5 * (up if over else m) + (.2 if over else -.25), y + .14, "%.2f" % (1e5 * m), va="center", ha="left" if over else "right", fontsize=8.5, fontweight="bold")
    x.axvline(1e5 * LIMIT, color=WARM, lw=1.2, zorder=0); x.text(1e5 * LIMIT + .1, 3.62, "limit for separate copies, 5.83", color=INK, fontsize=8, va="center")
    x.set_yticks(range(4), names[::-1], fontsize=8); x.tick_params(axis="y", length=0, labelcolor=INK); x.set_ylim(-.45, 3.8); x.set_xlim(0, 12.6); x.set_xlabel("squared error of the measured misfit, times 100,000")
    for k in ("top", "right", "left"): x.spines[k].set_visible(False)
    out = pathlib.Path(__file__).resolve().parents[2] / "studies" / "misfit_magnifier_tests.pdf"; fig.savefig(out, metadata={"CreationDate": None})


if __name__ == "__main__": main()
