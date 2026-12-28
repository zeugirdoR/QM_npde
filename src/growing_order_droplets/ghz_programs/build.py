#!/usr/bin/env python3
"""Write the two fixed OpenQASM 2 examples or print a program for one observation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Left-to-right characters give the bits at coordinates 0,1,...,d-1.
DATA = {
    4: ["1100", "0101", "1111", "0010"],
    6: ["101010", "110111", "000001", "001100"],
}

def circuit(row, t, flip=0):
    """row is a binary string in coordinate order. flip controls the dephasing branch."""
    if len(row) < 2 or set(row)-{"0", "1"} or flip not in (0, 1):
        raise ValueError("Expected at least two binary coordinates and flip in {0,1}")
    if not 0.0 <= t <= math.pi/2:
        raise ValueError("Use a marker angle between zero and pi/2")
    d = len(row)
    marked = t != math.pi/2
    out = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{2*d if marked else d}];",
           f"creg c[{d}];", "h q[0];"]
    for j in range(1, d):
        out.append(f"cx q[{j-1}],q[{j}];")
    for j, bit in enumerate(row):
        if bit == "1":
            out.append(f"z q[{j}];")
    if flip:
        out.append("z q[0];")
    if marked:
        a = math.pi/2 - t
        for j in range(d):
            out.extend([f"ry({a:.17f}) q[{d+j}];", f"cx q[{j}],q[{d+j}];",
                        f"ry({-a:.17f}) q[{d+j}];", f"cx q[{j}],q[{d+j}];"])
    out += [f"h q[{j}];" for j in range(d)]
    out += [f"measure q[{j}] -> c[{j}];" for j in range(d)]
    return "\n".join(out)+"\n"

def build():
    records = []
    for d, rows in DATA.items():
        for j, row in enumerate(rows):
            for label,t in (("partial", math.pi/3), ("max", math.pi/2)):
                for flip in (0,1):
                    name = f"d{d}_r{j}_{label}_f{flip}.qasm"
                    text = circuit(row, t, flip).encode("ascii")
                    (HERE/name).write_bytes(text)
                    records.append(dict(file=name, d=d, index=j, row=row, angle=t, setting=label,
                                        flip=flip, sha256=hashlib.sha256(text).hexdigest()))
    manifest = dict(rows=DATA, programs=records)
    (HERE/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="ascii")
    print("Wrote", len(records), "programs and manifest.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--row", help="Print OpenQASM for one binary input in coordinate order")
    ap.add_argument("--t", type=float, default=math.pi/2, help="Marker tuning in radians")
    ap.add_argument("--flip", type=int, choices=(0,1), default=0, help="Extra phase bit")
    ap.add_argument("--save", action="store_true", help="Regenerate the bundled examples")
    args = ap.parse_args()
    if args.save:
        build()
    elif args.row is not None:
        print(circuit(args.row,args.t,args.flip), end="")
    else:
        ap.print_help()
