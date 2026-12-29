"""Check archived encoding results with the Python 3.10+ standard library.

Run python3 -I tools/verify_encoding.py from the repository root.
This checks saved evidence. No compiler, simulator or hardware job runs.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(xs, ys, tol=1e-12):
    return len(xs) == len(ys) and all(
        math.isclose(float(x), y, rel_tol=0, abs_tol=tol) for x, y in zip(xs, ys)
    )


def example(folder, demo):
    ref = json.loads((demo / "reference.json").read_text())
    counts = json.loads((folder / "counts.json").read_text())
    out = json.loads((folder / "decoded.json").read_text())
    check(counts == ref["counts"] and sum(counts.values()) == 64, "Terminal counts")
    check(json.loads((folder / "demo_modes.json").read_text()) == ref["modes"], "Wire order")
    check(close(out["mass"], ref["mass"]) and abs(sum(out["mass"]) - 1) < 1e-12, "Masses")
    check(close(out["height"], [8*x for x in ref["mass"]]), "Density heights")
    seven = (folder / "seven.qasm").read_text()
    original = (demo / "threefold.qasm").read_text()
    angles = re.compile(r"\(([-+.0-9eE]+)\)")
    check(angles.sub("()", seven) == angles.sub("()", original), "Seven-qubit gate sequence")
    check(close(angles.findall(seven), list(map(float, angles.findall(original)))), "Angles")
    for name, wires, ry, cx in [("seven", 7, 7, 162), ("demo12", 12, 4095, 4094)]:
        program = (folder / (name + ".qasm")).read_text()
        ops = Counter(re.findall(r"^(\w+)", program, re.M))
        measured = wires if "measure q -> c;" in program else ops["measure"]
        check(f"qreg q[{wires}];" in program and
              (ops["ry"], ops["cx"], measured) == (ry, cx, wires), name)
    print("Seven-qubit reference, 64 shots, eight masses and 12-qubit loader counts verified.")


def compile_table(folder):
    # Original width and CX count, then min/max native two-qubit gates on Miami and Fez.
    expected = {
        "threefold": (7, 162, (102, 105), (132, 138)),
        "demo12": (12, 4094, (5850, 6330), (8295, 9074)),
        **{f"chain_{n}": (15, 504, (369, 387), (561, 570)) for n in (256, 4096, 65536)},
    }
    with (folder / "compiled.csv").open(newline="") as src:
        records = list(csv.DictReader(src))
    for key, (width, cx, miami, fez) in expected.items():
        for target, bounds in [("fake_miami", miami), ("fake_fez", fez)]:
            rows = [r for r in records if r["name"] == key and r["target"] == target]
            check(sorted(int(r["seed"]) for r in rows) == [14, 32, 75], f"{key} {target} seeds")
            check(all((int(r["qubits"]), int(r["raw_cx"])) == (width, cx) for r in rows),
                  f"{key} input gates")
            gates = [int(r["native_2q"]) for r in rows]
            check((min(gates), max(gates)) == bounds, f"{key} {target} gate range")
        if key == "demo12":
            depths = [int(r["two_qubit_depth"]) for r in records if r["name"] == key]
            check((min(depths), max(depths)) == (4510,6651), "Tree two-qubit depth")
        print(f"{key:>12}   Miami {miami[0]}–{miami[1]}   Fez {fez[0]}–{fez[1]}")


def records(folder):
    timing = (folder / "input_audit.txt").read_text().splitlines()
    rows = [s.split() for s in timing if s and s[0].isdigit()]
    check([int(r[0]) for r in rows] == [256, 4096, 65536], "Timing sample sizes")
    for row, values in zip(rows, [(3.6561, .6059, .3479), (3.8132, .5995, .3694),
                                  (4.7248, .5984, .3588)]):
        check(close(row[1:4], values, 5.1e-5) and float(row[-1]) == 504, "Host times and CX")
    print("CPU input, program emission and cached decoding times verified.")
    checks = (folder / "loader_checks.txt").read_text().splitlines()
    check(len(checks) == 3, "Loader test count")
    for n, line in zip((256,4096,65536), checks):
        check(line.startswith(f"N={n} ") and "Ry=4095" in line and "CX=4094" in line
              and 0 <= float(line.split("=")[-1]) <= 1.9e-15, f"Loader check at {n}")
    for n, toffoli, cnot in [(256,5632,37376), (4096,90112,598016), (65536,1441792,9568256)]:
        check(n*2*(12-1) == toffoli and 6*toffoli+n*(2+12) == cnot,
              f"Sequential loader estimate at {n}")
    lines = (folder / "noise.txt").read_text().splitlines()
    summary = [s.split() for s in lines if "H(word," in s]
    check([r[0] for r in summary] == ["ideal", "fake_miami", "fake_fez"], "Model order")
    samples = [s.split() for s in lines if "shots, mean" in s]
    check([int(r[0]) for r in samples] == [64, 1024] * 3, "Shot budgets")
    check(close([r[-3] for r in samples], [.004578, .001185, .006550, .003553, .008499,
                                          .006222], 5.1e-7), "Decoded Hellinger distances")
    check(close([float(r[3]) for r in summary], [0.,.147989,.218917], 5.1e-7), "Word law H")
    check(close([float(r[-1]) for r in summary], [0.,.003346,.006087], 5.1e-7), "Decoder H")
    print("Noiseless and two snapshot-model Hellinger means verified.")


def archive(folder):
    with ZipFile(folder / "QM_npde_encoding.zip") as z:
        seen = set()
        for entry in z.infolist():
            if entry.is_dir():
                continue
            name = PurePosixPath(entry.filename).relative_to("QM_npde_encoding")
            check(".." not in name.parts and name not in seen, f"Invalid archive path {name}")
            seen.add(name)
            if str(name) != "README.md":  # The repository may add instructions to the guide.
                check(z.read(entry) == (folder / name).read_bytes(), f"Archive mismatch {name}")
        check(len(seen) >= 24 and PurePosixPath("hybrid.py") in seen, "Incomplete kit")
    print(f"Matched {len(seen)-1} archive members to loose files, excluding the guide.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    root = parser.parse_args().root
    kit = root / "encoding"
    example(kit, root / "examples" / "three_sample")
    compile_table(kit)
    records(kit)
    archive(kit)
    print("All encoding checks passed.")
