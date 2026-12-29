"""Rebuild the CSV example and optionally check statevectors or the 15-wire study.

The CSV check uses just NumPy and SciPy. --statevectors requires Qiskit.
--study DIR requires the extracted three_sample.zip, its dependencies and build.
No live device or service is accessed.
"""
from pathlib import Path
import argparse
from collections import Counter
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "encoding"
sys.path.insert(0, str(KIT))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def csv_example():
    rows = np.loadtxt(KIT / "demo.csv", delimiter=",", ndmin=2)
    modes = json.loads((KIT / "demo_modes.json").read_text())
    code, state = hybrid.make(rows, 1, modes)
    counts = json.loads((KIT / "counts.json").read_text())
    reference = json.loads((ROOT / "examples/three_sample/reference.json").read_text())
    q = hybrid.decode(state, counts)
    err = max(abs(q - np.asarray(reference["mass"])))
    require(rows.shape == (256, 3) and err < 1e-12, "Seven-wire mass comparison")
    require(abs(sum(q)-1) < 1e-12 and np.min(q) >= 0, "Density normalization")
    print(f"Seven wires, CSV to decoded mass, maximum difference {err:.3g}")
    return code


def statevectors(code):
    from qiskit import qasm2
    from qiskit.quantum_info import Statevector

    def vector(q):
        return Statevector.from_instruction(q.remove_final_measurements(inplace=False))

    original = qasm2.load(ROOT / "examples/three_sample/threefold.qasm")
    require(vector(qasm2.loads(code)).equiv(vector(original)), "Seven-wire QASM state")
    print("Seven-wire state matches the archived program up to global phase.")
    # Match the RNG sequence used by load_histogram.py.
    rng = np.random.default_rng(3719)
    for n in (256, 4096, 65536):
        labels = rng.integers(0, 4096, n)
    desired = np.sqrt(np.bincount(labels, minlength=4096) / n)
    got = vector(qasm2.load(KIT / "demo12.qasm")).data
    err = max(abs(got - desired))
    require(err < 1e-12, "Empirical-root amplitudes")
    print(f"Twelve wires, maximum amplitude error {err:.3g}")


def comparison(study):
    # Run the original study separately so imports cannot alias the portable
    # encoder's modules. Exchange the synthetic matrix and counts through temporary files.
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as dest:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--export-fixtures", dest], cwd=study, check=True)
        for n in (256, 4096, 65536):
            with np.load(Path(dest) / f"{n}.npz", allow_pickle=False) as record:
                _, state = hybrid.make(record["x"], 3, record["modes"].tolist())
                counts = json.loads(str(record["counts"]))
                err = max(abs(hybrid.decode(state, counts) - record["q"]))
                require(err < 1e-12, "Fifteen-wire comparison")
                print(f"Fifteen wires, {n} rows, maximum mass difference {err:.3g}")


def export_fixtures(dest):
    # The separate process has access to the expanded study and its native library.
    sys.path.insert(0, str(Path.cwd()))
    import tri_study as ts
    import tri
    import truth
    for n in (256, 4096, 65536):
        row = next(v for v in ts.get() if v["case"] == "chain" and v["n"] == n)
        grid = tri.Grid(4, 3)
        x = truth.data("chain", grid, n, row["seed"])
        src = tri.source(grid, x)
        rule = tri.fitted(n)
        z, phase, sites = tri.inputs(src, rule)
        words = tri.run(z, phase, rule, 64, ts.seed(row), True)[1]
        counts = Counter("".join(str(int(e)) for e in word[::-1]) for word in words)
        q = tri.from_words(x, words, 3)[1]
        np.savez(Path(dest) / f"{n}.npz", x=x, modes=src[3][sites],
                 counts=json.dumps(counts), q=q)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--statevectors", action="store_true")
    cli.add_argument("--study", type=Path)
    cli.add_argument("--export-fixtures", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.export_fixtures:
        export_fixtures(args.export_fixtures)
    else:
        import hybrid
        program = csv_example()
        if args.statevectors:
            statevectors(program)
        if args.study:
            comparison(args.study.resolve())
