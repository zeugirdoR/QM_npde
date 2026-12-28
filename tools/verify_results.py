#!/usr/bin/env python3
"""Check the paper's headline results using archived records, with Python 3.9+.

Run from the repository root, or pass the directory containing the study ZIPs.
This recomputes summaries and checks the parity formula. It does not execute
archived code, rerun the simulations, time hardware, or prove the optical bounds.
"""
import argparse
import json
from collections import Counter
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


def check(condition, description):
    if not condition:
        raise ValueError(description)


def bundle(root, name):
    files = list(root.rglob(name + ".zip"))
    check(len(files) == 1, f"Expected one {name}.zip in {root}, found {len(files)}")
    return ZipFile(files[0])


def report(label, value, target, places=6):
    actual = f"{value:.{places}f}"
    expected = f"{target:.{places}f}"
    check(actual == expected, f"{label} gave {actual}, expected {expected}")
    print(f"  {label:<30} {actual}")


def parity(root):
    print("Hidden parity, 256 observations, absolute coefficient 0.8")
    with bundle(root, "growing_order_droplets") as z:
        data = json.loads(z.read("dg_results.json"))
    rows = [r for r in data if r.get("a") == 0.8 and r["n"] == 256]
    check(Counter(r["d"] for r in rows) == {d: 64 for d in (6, 9, 12, 15)}, "Parity strata")
    for r in rows:
        a, b, scores = r["sign"], r["estimate"], r["res"]
        check(r["hit"] and r["mask"] == r["true"], "Incorrect parity mask")
        affinity = (sqrt((1+a)*(1+b)) + sqrt((1-a)*(1-b))) / 2
        h = sqrt(max(0, 1 - affinity))
        for key in ("chain", "direct"):
            check(isclose(h, scores[key], abs_tol=1e-10), f"Parity identity, seed {r['seed']}")
    for key, target in [("chain", .024531), ("direct", .024531), ("degree3", .326308),
                        ("dephased", .324920), ("refit", .017208)]:
        report(key + " H", mean(r["res"][key] for r in rows), target)
    report("zero coefficient lower bound", sqrt(1 - (sqrt(1.8) + sqrt(.2))/2), .324920)
    weak = [r for r in data if r.get("a") == .2 and r["d"] == 15 and r["n"] == 256]
    check(len(weak) == 64 and sum(r["hit"] for r in weak) == 4, "Weak parity detection")


def directions(root):
    print("Directional search, 48 dimensions, true direction in bank")
    with bundle(root, "momentum_droplets") as z:
        data = json.loads(z.read("high.json"))
    rows = [r for r in data if r["mode"] == "in" and r["d"] == 48]
    check(len(rows) == 24 and all(r["hit"] for r in rows), "Direction discovery")
    for i, key, h, ms in [(0, "H", .01666, 1.537), (1, "forest", .23029, 4.265)]:
        name = ("routing", "forest")[i]
        report(name + " H", mean(r[key] for r in rows), h, 5)
        report(name + " CPU ms", median(median(r["time"][i]) for r in rows), ms, 3)
    outside = [r for r in data if r["mode"] == "outside"]
    check(len(outside) == 72 and not any(r["selected"] for r in outside), "Out-of-bank detections")
    report("out of bank H, all dimensions", mean(r["H"] for r in outside), .22975, 5)


def memory(root, name, prefix, targets):
    print(f"{name}, 480 held-out fits and 30 timed datasets")
    with bundle(root, name) as z:
        records = [r for part in ("test", "repeat")
                   for r in json.loads(z.read(f"{prefix}_{part}.json"))]
        times = json.loads(z.read(f"{prefix}_time.json"))["rows"]
    rows = [r for r in records if r["case"] != "sign12"]  # Separate 12D stress test
    strata = [(c, n) for c in ("chain", "mixture", "blocks", "joint", "bend")
              for n in (256, 4096, 65536)]
    for subset, count in ((rows, 32), (times, 2)):
        check(Counter((r["case"], r["n"]) for r in subset) == dict.fromkeys(strata, count),
              f"{name} unbalanced strata")
        check(len({r["seed"] for r in subset}) == len(subset), f"{name} repeated seeds")
    for key, (h, ms) in targets.items():
        report(key + " H", mean(r["res"][key] for r in rows), h)
        if ms is not None:
            report(key + " CPU ms", median(median(r["times"][key]) for r in times), ms, 2)


def sensing(root):
    print("Optical minimax bounds, percentage reduction in integrated squared risk")
    with bundle(root, "oscillator_lab") as z:
        rows = [line.split() for line in z.read("reference/comparison.txt").decode().splitlines()]
    for n, gap in [(100000, 9.4), (1000000, 30.7)]:
        pair, = [r for r in rows if r[:2] == ["10.00", "0.02"] and r[3] == str(n)
                 and r[5] == "0.000"]  # Both quadratures, 10 dB and 2% additional loss
        report(f"coherent light, {n} slots", 100*(1 - float(pair[6])/float(pair[7])), gap, 1)
    with bundle(root, "squeezed_benchmark") as z:
        rows = [line.split() for line in z.read("reference/four.txt").decode().splitlines()]
    pair, = [r for r in rows if r[:2] == ["1000000", "0.03"]]
    report("independent probes, four terms", 100*(1 - float(pair[2])/float(pair[3])), 15.27, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="?", type=Path, default=Path("studies"))
    root = parser.parse_args().studies
    parity(root)
    directions(root)
    memory(root, "three_sample", "tri", {
        "coh": (.244707, 22.22), "deph": (.244785, 13.60), "same_deph": (.244666, None),
        "mix": (.244541, 13.30), "local": (.244586, 13.29)})
    memory(root, "weak_memory", "weak", {
        "coh": (.244604, 8.93), "deph": (.244735, 5.62), "same_deph": (.244741, None),
        "agreement": (.244337, 3.12)})
    sensing(root)
    print("All checks passed.")


if __name__ == "__main__":
    main()
