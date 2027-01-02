"""Offline replay of Q2b. Run without -O so that all integrity checks execute."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "K48"))
import adaptive_magnifier as am
import fit
from comparator import BITS, source_state


def read(name):
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def verify():
    """Check the public source commitment and aggregate shot accounting."""
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    frozen, data = read("frozen.json"), read("ledger.json")
    sensitivity = read("sensitivity.json")
    assert hashlib.sha256((BASE / "ledger.json").read_bytes()).hexdigest() == sensitivity["ledger_sha256"]
    assert hashlib.sha256(Path(am.__file__).read_bytes()).hexdigest() == sensitivity["numerical_crosscheck"]["module_sha256"]
    assert all(data[k] == value for k, value in frozen.items())
    payload = json.dumps({k: data[k] for k in ("salt", "sources")}, indent=2) + "\n"
    assert hashlib.sha256(payload.encode()).hexdigest() == frozen["seal"]
    assert data["n_sources"] == 24 and data["backend"] == "ibm_kingston"
    assert Counter(s["edge"] for s in data["sources"]) == {"none": 8, "0-1": 8, "1-2": 8}
    scout, one, two = (data[k] for k in ("scout", "stage1", "stage2"))
    freeze_time = datetime.fromisoformat("2027-01-02T16:40:07+00:00")
    scout_time = datetime.fromisoformat(scout["timestamps"]["created"].replace("Z", "+00:00"))
    assert freeze_time < scout_time
    order = np.argsort(scout["clean"])[::-1][:4]
    assert np.array_equal(order, scout["selected_4_indices"])
    assert np.mean(np.asarray(scout["clean"])[order]) >= data["keep_threshold"]
    assert one["sets"] == two["sets"] == scout["selected_4_sets"]
    assert one["returned_wall_shots"] == 18000 and two["returned_wall_shots"] == 54000
    assert sum(r["quantum_seconds"] for r in (scout, one, two)) == 30
    x = np.asarray(one["counts"])
    C = {k: np.asarray(c) for k, c in two["counts"].items()}
    assert x.shape == (24, 4, 8) and np.all(x.sum(-1) == 750)
    assert set(C) == set(am.STAGE2_BLOCKS)
    assert all(t.shape == x.shape and np.all(t.sum(-1) == 125 * am.STAGE2_BLOCKS[k]) for k, t in C.items())
    checks = [Counter() for _ in range(24)]
    for entry in two["pub_manifest"]:
        for idx in entry["source_indices"]:
            assert one["fits"][idx]["edge"] == entry["fit_edge"]
            checks[idx][entry["kind"]] += 1
    assert all(dict(row) == am.STAGE2_BLOCKS for row in checks)
    assert x.sum() + 3 * sum(t.sum() for t in C.values()) == 720000
    return data, x, C


def density_scores(states, true):
    """Use magnitude for probability amplitudes and signed overlaps for infidelity."""
    z = np.asarray(states, float)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    h = np.linalg.norm(np.abs(z) - true, axis=1) / math.sqrt(2)
    loss = 1 - (z * true).sum(1)**2
    return h, loss


def rotation(r):
    return am.exact_statevector(am.parse_edge_name(r["edge"]), r["alpha"], r["theta"])


def replay():
    data, x, C = verify()
    # Refit on counts alone. The actual second-stage settings were individual.
    settings = data["stage1"]["fits"]
    pooled = fit.pilot(x)
    assert not any(r["fallback"] for r in pooled)
    assert [r["edge"] for r in pooled] == [r["edge"] for r in settings]
    for p, s in zip(pooled, settings):
        t = p["individual"]
        assert max(abs(np.r_[t["alpha"], t["theta"], t["vis"]] -
                       np.r_[s["alpha"], s["theta"], s["vis"]])) < 1.e-4
    decoded = fit.decode(settings, C)
    for z, ref in zip(decoded, data["estimates"]):
        assert z["edge_name"] == ref["edge_name"]
        for key in ("psi_projected", "psi_nonparam", "d_balanced", "F_mean"):
            assert np.max(np.abs(np.asarray(z[key]) - ref[key])) < 2.e-5

    # Reproduce the retrospective correction by a separate probability-table formula.
    vis = np.array([r["vis_individual"] for r in pooled])
    for j, r in enumerate(pooled):
        v = np.delete(vis, j).mean()
        assert abs(v - r["vis"]) < 1.e-14
        corrected = (x[j].sum(0) / 3000. - (1. - v) / 8.) / v
        assert corrected.min() > 0.
        marginal = corrected @ BITS
        cells = np.where(BITS, marginal, 1. - marginal)
        e = am.parse_edge_name(r["edge"])
        if e is None:
            q = cells.prod(1)
        else:
            i, k = e
            labels = BITS[:, i] + 2 * BITS[:, k]
            q = np.bincount(labels, weights=corrected)[labels] * cells[:, 3-i-k]
        assert np.max(np.abs(rotation(r) - np.sqrt(q))) < 1.e-12

    # Scoring begins here. Read the disclosed truth and create the original comparator.
    true = np.array([source_state(s) for s in data["sources"]])
    edges = [s["edge"] for s in data["sources"]]
    rng = np.random.default_rng(data["comparator_seed"])
    ideal = []
    for s, u in zip(data["sources"], true):
        v = rotation(s)
        assert max(abs(u-v)) < 1.e-14
        sample = rng.multinomial(30000, v*v)
        ideal.append(am.fit_structure_from_counts(sample, fit_visibility=False))
    graph = [sum(g == t for g, t in zip(edges, guess)) for guess in
             ([r["edge"] for r in settings], [r["edge_name"] for r in decoded],
              [r["edge_name"] for r in ideal])]
    assert graph == [24, 24, 24]
    comparator = [am.exact_statevector(t["edge"], t["alpha"], t["theta"]) for t in ideal]
    assert np.min(comparator) > 0
    assert np.min([z["psi_projected"] for z in decoded]) > 0
    states = {
        "individual pilot": [rotation(s) for s in settings],
        "pooled pilot (retrospective)": [rotation(p) for p in pooled],
        "raw hardware": [z["psi_nonparam"] for z in decoded],
        "projected hardware": [z["psi_projected"] for z in decoded],
        "ideal Z BIC": comparator,
    }
    results = {key: density_scores(arr, true) for key, arr in states.items()}
    for name, label in [("projected hardware", "err_projected"), ("raw hardware", "err_nonparam"),
                        ("ideal Z BIC", "z30k_err_projected")]:
        saved = np.array([r[label] for r in data["diagnostics"]["per_source"]])
        assert np.max(abs(saved - results[name][1])) < 2.e-8
    print("Commitment and count checks passed. QPU charge including scout: 30 s.")
    print("Correct graphs out of 24 (first stage, final, ideal BIC):", *graph)
    print(f'{"Estimator":<30} {"mean H":>12} {"mean H^2":>14} {"mean infidelity":>18}')
    for key, (h, loss) in results.items():
        print(f"{key:<30} {h.mean():12.9f} {(h*h).mean():14.8g} {loss.mean():18.10g}")
    qh, qloss = results["projected hardware"]
    zh, zloss = results["ideal Z BIC"]
    assert abs(qh.mean() - .00299834) < 1.e-6 and abs(zh.mean() - .00367299) < 1.e-6
    wins = int(sum(qloss < zloss))
    tail = sum(math.comb(24, k) for k in range(wins, 25)) / 2**24
    assert wins == 18 and np.array_equal(qloss < zloss, qh < zh)
    assert tail == data["diagnostics"]["paired_sign_test_vs_ideal_z30k"]["onesided_exact_p"]
    print(f"Frozen infidelity comparisons: {wins}/24, one-sided sign tail {tail:.9f}")
    print(f"Mean H reduction vs ideal BIC: {1-qh.mean()/zh.mean():.3%}")
    p0, p1 = results["individual pilot"], results["pooled pilot (retrospective)"]
    print("Retrospective pooling, sources improved:", int(sum(p1[0] < p0[0])))
    print("Individual visibility at a boundary:", int(sum((vis < .7000001) | (vis > .9999999))))
    for name, arr in [("individual", p0), ("pooled", p1)]:
        print(f"Maximum {name} first-stage angle in radians: {np.arcsin(np.sqrt(arr[1].max())):.7f}")
    assert abs(p1[1].mean() - .000710319655) < 1.e-7
    print("PASS")


if __name__ == "__main__":
    replay()
