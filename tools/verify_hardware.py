"""Check the IBM Fez records offline with the Python 3.10+ standard library.

Run python3 -I tools/verify_hardware.py from the repository root.
This rescoring starts with the saved CPU pilot and all 3,200 ordered words.
Use the full benchmark verifier to regenerate the inputs and bootstrap draws.
"""
import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import fmean, median


# Job ID, bindings, shots per binding, billed seconds, SHA-256 of the ordered
# measurement bytes (one 7-bit word per byte, input index first).
JOBS = {
    "ibm_coherent": ("dcph7r4f4m3s73cn7sm0", 25, 64, 3,
                     "a57c24dfbe1e6df8a2b58425ad062dd175e0a2ae9b98b438b20c160147b5dece"),
    "ibm_dephased": ("dcph7tsf4m3s73cn7sog", 1600, 1, 4,
                     "2dafd79c24c70dff23c533525bdaa1eb614b4ed9c988cddc3b219b583dbb80dd"),
}
# Rounded H and batch time (ms) from the hardware run.
RESULTS = {
    "ibm_coherent": (.05490, 10078.532), "ibm_dephased": (.05340, 12337.118),
    "sampled_swaps": (.04905, 12.783), "exact_dephased": (.04913, 13.107),
    "exact_coherent": (.04983, 14.346), "pilot": (.05293, 4.760),
    "half_count": (.05636, .191), "empirical": (.05765, .175),
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(a, b, tol=1e-12):
    check(abs(a-b) <= tol, f"{a} differs from {b}")


def hellinger(p, q):
    return math.sqrt(sum((math.sqrt(x)-math.sqrt(y))**2 for x, y in zip(p, q, strict=True))/2)


def decode(pilot, words, ref):
    # Match the pilot's butterfly summation order before breaking any mode ties.
    root = list(map(math.sqrt, pilot))
    for step in (1, 2, 4):
        for i in range(8):
            if not (i & step):
                a, b = root[i], root[i+step]
                root[i], root[i+step] = a+b, a-b
    modes = sorted(range(1, 8), key=lambda i: (-abs(root[i]), i.bit_count(), i))
    if ref:  # The hand-constructed example pins its wire order.
        for u, v in zip(root, ref["root"], strict=True):
            close(u / math.sqrt(8), v)
        modes = ref["modes"]
    means = [1 - 2*sum((x >> i) & 1 for x in words)/len(words) for i in range(7)]
    lo, hi = -.5, 1.5
    for _ in range(64):
        shift = (lo + hi)/2
        gains = [min(1, max(0, shift + .5*z)) for z in means]
        if sum(gains) < 7*.65:
            lo = shift
        else:
            hi = shift
    for i, gain in zip(modes, gains, strict=True):
        root[i] *= gain
    mass = [sum((-1)**((i & j).bit_count())*v for i, v in enumerate(root))**2 for j in range(8)]
    return [x/sum(mass) for x in mass]


def job(key, row, audit, pilot, ref):
    job_id, bindings, shots, seconds, digest = JOBS[key]
    ibm = row["ibm"]
    check(ibm["job_id"] == row["job_id"] == job_id and ibm["backend"] == "ibm_fez"
          and ibm["status"] == "DONE" and ibm["qpu_seconds"] == seconds
          and ibm["usage"]["status"] == "complete", key)
    check(audit == dict(ibm, words=1600, identical_ordered_words=True), "Retrieval record")
    stamps = ibm["timestamps"]
    created, running, done = (datetime.fromisoformat(stamps[k]) for k in ("created", "running", "finished"))
    close((running-created).total_seconds(), ibm["queue_seconds"])
    close((done-running).total_seconds(), ibm["execution_seconds"])
    times = row["seconds"]
    close(sum(t for k, t in times.items() if k != "total"), times["total"])
    check((row["bindings"], row["shots_per_binding"], row["samples_per_input"]) ==
          (bindings, shots, 64), "Shot schedule")
    words = row["words"]
    check(len(words) == 25 and all(len(w) == 64 for w in words)
          and all(type(x) is int and 0 <= x < 128 for w in words for x in w), "Word shape")
    check(hashlib.sha256(bytes(x for w in words for x in w)).hexdigest() == digest, "Ordered words")
    for i, w in enumerate(words):
        close(fmean(x.bit_count() for x in w), row["weight_observed"][i])
        q = decode(pilot[i], w, ref if i == 0 else None)
        close(hellinger(q, row["masses"][i]), 0)
    close(sum((1-z)/2 for z in ref["initial"]), row["weight_expected"][0])
    print(f"{key}: {job_id}, 1,600 words, 25 decoded densities, {seconds} billed QPU s")


def verify(root):
    folder = root / "hardware" / "actual"
    d = json.loads((folder / "hardware.json").read_text())
    audit = json.loads((folder / "ibm_verification.json").read_text())
    ref = json.loads((root / "examples/three_sample/reference.json").read_text())
    rows = d["methods"]
    check(d["mode"] == "IBM Open hardware" and d["backend"] == audit["backend"] == "ibm_fez",
          "Hardware source")
    laws = ["uniform", "product", "parity", "cluster"]
    check(d["inputs"] == ["archived"] + laws*6 and d["shots_per_input"] == 64
          and d["n_per_fit"] == 256 and d["true_mass"][0] is None, "Experiment design")
    check(rows.keys() == RESULTS.keys() and audit["jobs"].keys() == JOBS.keys(), "Method coverage")
    coherent, dephased = (rows[k] for k in JOBS)
    circuit = coherent["circuit"]
    check(circuit == dephased["circuit"] and circuit["depth"] == 269 and
          circuit["two_qubit"] == circuit["gates"]["cz"] == 132 and
          sorted(circuit["readout"]) == circuit["wires"] and len(circuit["wires"]) == 7, "Mapping")
    for key in JOBS:
        row = rows[key]
        kind = key.removeprefix("ibm_")
        ledger = json.loads((folder / f"{kind}.json").read_text())
        summary = {"H", "mean_H", "mean_H_by_law", "archived_H_to_matching_exact_output",
                   "mean_H_to_matching_exact_output"}
        check(ledger == {k: v for k, v in row.items() if k not in summary}, key + " ledger")
        job(key, row, audit["jobs"][key], rows["pilot"]["masses"], ref)
        ideal = rows["exact_" + kind]["masses"]
        errors = [hellinger(x, y) for x, y in zip(row["masses"], ideal, strict=True)]
        close(errors[0], row["archived_H_to_matching_exact_output"])
        close(fmean(errors[1:]), row["mean_H_to_matching_exact_output"])
    product = [math.prod(p if i & (1 << j) else 1-p for j, p in enumerate((.25, .55, .75)))
               for i in range(8)]
    parity = [(1 + .65*(-1)**i.bit_count())/8 for i in range(8)]
    cluster = [.37, .04, .03, .06, .05, .08, .07, .30]
    expected = [[1/8]*8, product, parity, cluster]*6
    for true, target in zip(d["true_mass"][1:], expected, strict=True):
        close(hellinger(true, target), 0)
    scores = {}
    for key, row in rows.items():
        q = row["masses"]
        check(len(q) == 25 and row["H"][0] is None, "Scored inputs")
        for mass in q:
            check(len(mass) == 8 and min(mass) >= 0, "Estimated octant masses")
            close(sum(mass), 1)
        h = [hellinger(p, r) for p, r in zip(d["true_mass"][1:], q[1:], strict=True)]
        for x, y in zip(h, row["H"][1:], strict=True):
            close(x, y)
        for i, law in enumerate(laws):
            close(fmean(h[i::4]), row["mean_H_by_law"][law])
        scores[key] = h
        close(fmean(h), row["mean_H"])
        elapsed = row["seconds"]["total"]
        if key not in JOBS:
            check(len(row["batch_seconds_repeats"]) == 11, "CPU repetitions")
            close(elapsed, median(row["batch_seconds_repeats"]))
        check((round(fmean(h), 5), round(1000*elapsed, 3)) == RESULTS[key], key)
        print(f"{key:>16}   mean H {fmean(h):.7f}   {1000*elapsed:10.3f} ms")
    for key, values in scores.items():
        if key == "ibm_coherent":
            continue
        pair = d["coherent_minus_other"][key]
        delta = [a-b for a, b in zip(scores["ibm_coherent"], values, strict=True)]
        close(fmean(delta), pair["mean_H_difference"])
        check(sum(x < -1e-12 for x in delta) == pair["coherent_wins"]
              and sum(abs(x) <= 1e-12 for x in delta) == pair["ties"], key)
    # Compare saved intervals to the printed endpoints. NumPy replays the draws in verify.py.
    for key, bounds in (("ibm_dephased", [-.00104, .00391]), ("sampled_swaps", [.00337, .00840])):
        interval = d["coherent_minus_other"][key]["paired_stratified_bootstrap_95"]
        check([round(x, 5) for x in interval] == bounds, key + " interval")
    span = datetime.fromisoformat(dephased["finish_utc"]) - datetime.fromisoformat(coherent["start_utc"])
    close(span.total_seconds() + d["access_and_backend_discovery_seconds"], 29.742, .0005)
    print("Verified 3,200 recorded words, 24 population scores per method and paired contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    verify(parser.parse_args().root)
