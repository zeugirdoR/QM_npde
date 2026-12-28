#!/usr/bin/env python3
"""Emit OpenQASM 2 for a row of data-dependent nearest-neighbor transfers."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = {
    4: ["1100", "0101", "1111", "0010"],
    6: ["101010", "110111", "000001", "001100"],
    8: ["11001100", "10000001", "11110011", "10101000"],
    10: ["1100110000", "1000000100", "1111001100", "1010100000"],
}

def exchange(i,j,angle):
    """Map |10> to cos(angle)|10> + sin(angle)|01> in (i,j) order."""
    return [f"cx q[{j}],q[{i}];", f"ry({angle:.17f}) q[{j}];",
            f"cx q[{i}],q[{j}];", f"ry({-angle:.17f}) q[{j}];",
            f"cx q[{i}],q[{j}];", f"cx q[{j}],q[{i}];"]

def circuit(row, angles, flip=0):
    if len(row)<1 or set(row)-{"0","1"} or flip not in (0,1):
        raise ValueError("Expected binary data and a binary phase bit")
    if len(angles)!=len(row) or not all(math.isfinite(t) for t in angles):
        raise ValueError("Expected one finite angle per edge")
    r = len(row)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{r+1}];",
             "creg c[1];", "h q[0];"]
    if flip:
        lines.append("z q[0];")
    for i,(bit,t) in enumerate(zip(row,angles)):
        lines.extend(exchange(i,i+1,t if bit=="0" else -t))
    lines.extend([f"h q[{r}];", f"measure q[{r}] -> c[0];"])
    return "\n".join(lines)+"\n"

def build():
    records = []
    for r,rows in DATA.items():
        for j,row in enumerate(rows):
            for label,t in (("partial",math.pi/3),("max",math.pi/2)):
                for flip in (0,1):
                    name = f"r{r}_row{j}_{label}_f{flip}.qasm"
                    text = circuit(row,[t]*r,flip).encode("ascii")
                    (HERE/name).write_bytes(text)
                    records.append(dict(file=name,r=r,index=j,row=row,angle=t,setting=label,
                                        flip=flip,sha256=hashlib.sha256(text).hexdigest()))
    (HERE/"manifest.json").write_text(json.dumps(dict(rows=DATA,programs=records),indent=2)+"\n",encoding="ascii")
    print("Wrote",len(records),"programs and manifest.json")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--row",help="Binary string in transfer order")
    ap.add_argument("--t",type=float,nargs="+",default=[math.pi/2],help="One common angle or a list of edge angles in radians")
    ap.add_argument("--flip",type=int,choices=(0,1),default=0)
    ap.add_argument("--save",action="store_true",help="Regenerate fixed examples")
    a=ap.parse_args()
    if a.save:build()
    elif a.row:
        print(circuit(a.row,a.t*len(a.row) if len(a.t)==1 else a.t,a.flip),end="")
    else:ap.print_help()
