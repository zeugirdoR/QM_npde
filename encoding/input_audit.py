"""Time the data path of the three-sample Droplet program without a QPU.

Extract studies/three_sample.zip from github.com/zeugirdoR/QM_npde into a
fresh directory. In that directory install the listed packages and run
`bash build.sh`. Pass its path to this script with Python 3.12, for example
`python3 input_audit.py ./three_sample`. Uses only local files.

One warm-up plus five repetitions on each of the 30 archived timing cases.
Values are medians of per-dataset medians, milliseconds. Timings exclude
disk I/O, outside data preparation, offline tuning, transpilation, network,
QPU execution, density queries, and evaluation against the true density.
QASM emission is a logical gate listing. The local simulator supplies 64
words for the cached decoder and is outside both host timing intervals.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("study", type=Path, help="Extracted three_sample.zip with libtri.so")
root = parser.parse_args().study.resolve()
if not (root / "libtri.so").is_file():
    parser.error("Compile the native simulator using bash build.sh in the extracted folder.")
sys.path.insert(0, str(root))
import tri
import tri_study as ts
import tri_gate.build as build
import truth


def step(grid, x, rule, seed):
    t0 = perf_counter_ns()
    source = tri.source(grid, x)
    feats = tri.features(source, rule.tau)
    means, phases, selected = tri.inputs(source, rule, feats)
    t1 = perf_counter_ns()
    qasm = build.circuit(means, phases, rule.g, rule.d, rule.R)
    t2 = perf_counter_ns()
    words = tri.run(means, phases, rule, 64, seed, True)[1]
    t3 = perf_counter_ns()
    z = feats["f"].copy()
    z[selected] = tri.read_words(words)
    masses = tri.decode(source, rule, z)
    t4 = perf_counter_ns()
    return np.array([t1-t0, t2-t1, t4-t3]) * 1.e-6, qasm, masses


cases = ts.read("time")["rows"]
rows = {r["seed"]:r for r in ts.get() + ts.get("repeat")}
results = []
for case in cases:
    row = rows[case["seed"]]
    grid = tri.Grid(row["d"], row["b"])
    n = row["n"]
    x = truth.data(row["case"], grid, n, row["seed"])
    rule = tri.fitted(n)
    seed = ts.seed(row)
    _, code, q = step(grid, x, rule, seed)
    assert code == list(tri.programs(x, grid.bits))[0][2]
    assert np.allclose(q, tri.fit(grid, x, rule, 64, seed), rtol=0, atol=1.e-14)
    med = np.median([step(grid, x, rule, seed)[0] for _ in range(5)], axis=0)
    results.append((n, *med, len(code), code.count("cx ")))
a = np.array(results)
print("N  features_ms  qasm_ms  cached_decode_ms  median_QASM_bytes  CX")
for n in (256, 4096, 65536):
    batch = a[a[:,0] == n]
    assert len(batch) == 10
    print(n, *[f"{v:.4f}" for v in np.median(batch[:,1:], axis=0)])

# Three histogram totals do not capture the separate pilot validation split.
counts = json.loads((root / "demo/reference.json").read_text())["input_counts"]
centers = ((np.arange(8)[:,None] >> np.arange(3)) % 2 + 0.5) / 2
rng = np.random.default_rng(111)
groups = [np.repeat(centers, a, 0) for a in counts]
programs = set()
for _ in range(200):
    rng.shuffle(groups[-1])
    programs.add(list(tri.programs(np.concatenate(groups), 1))[0][2])
print("Distinct demo programs after reordering only the third split:", len(programs))
