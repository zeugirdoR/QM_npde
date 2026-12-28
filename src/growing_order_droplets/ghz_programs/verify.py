#!/usr/bin/env python3
"""Pure standard library verification of the emitted OpenQASM subset."""
from collections import Counter
import hashlib
import json
from math import cos, fsum, pi, sin, sqrt
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TOL = 8e-13

def check(condition, message):
    if not condition:
        raise ValueError(message)

def maxerr(u,v):
    check(len(u)==len(v), "Array lengths differ")
    return max(abs(x-y) for x,y in zip(u,v))

def mean(rows):
    return [fsum(col)/len(rows) for col in zip(*rows)]

def parity(y):
    return 1-2*(y.bit_count()%2)

def law(d,a):
    return [(1+parity(y)*a)/(1<<d) for y in range(1<<d)]

def tv(p,q):
    return fsum(abs(x-y) for x,y in zip(p,q))/2

def hellinger(p,q):
    return sqrt(fsum((sqrt(x)-sqrt(y))**2 for x,y in zip(p,q))/2)

def replay(text):
    lines = text.splitlines()
    check(lines[:2]==["OPENQASM 2.0;", 'include "qelib1.inc";'], "Invalid header")
    width = int(re.fullmatch(r"qreg q\[(\d+)\];", lines[2])[1])
    d = int(re.fullmatch(r"creg c\[(\d+)\];", lines[3])[1])
    check(2<=d<=width<=14, "Witness verifier limit is 14 qubits")
    check(lines[-d:]==[f"measure q[{j}] -> c[{j}];" for j in range(d)], "Unexpected readout")
    n = 1<<width
    psi = [1.]+[0.]*(n-1)
    invroot = 1/sqrt(2)
    gates = Counter()
    for line in lines[4:-d]:
        m = re.fullmatch(r"cx q\[(\d+)\],q\[(\d+)\];", line)
        if m:
            i,j = map(int,m.groups())
            check(0<=i<width and 0<=j<width and i!=j, "Invalid CNOT")
            gates["cx"] += 1
            if width==d:
                check(abs(i-j)==1, "Nonlocal entangler in unmarked program")
            c,b = 1<<i,1<<j
            for k in range(n):
                if k&c and not k&b:
                    psi[k],psi[k^b] = psi[k^b],psi[k]
            continue
        m = re.fullmatch(r"(h|z|ry\(([^)]+)\)) q\[(\d+)\];", line)
        check(m is not None, "Unsupported instruction "+line)
        op,s,bit = m.groups()
        j = int(bit)
        check(0<=j<width, "Invalid target")
        b = 1<<j
        if op=="h":
            gates["h"]+=1
            u,v,w,z = invroot,invroot,invroot,-invroot
        elif op=="z":
            gates["z"]+=1
            u,v,w,z = 1.,0.,0.,-1.
        else:
            gates["ry"]+=1
            a = float(s)*.5
            u,v,w,z = cos(a),-sin(a),sin(a),cos(a)
        for left in range(0,n,2*b):
            for k in range(left,left+b):
                x,y = psi[k],psi[k+b]
                psi[k],psi[k+b] = u*x+v*y,w*x+z*y
    # Sum every unobserved marker configuration.
    probs = [fsum(x*x for x in psi[y::(1<<d)]) for y in range(1<<d)]
    check(abs(fsum(probs)-1.)<TOL, "Normalization failed")
    return probs,width,gates

def main():
    manifest = json.loads((HERE/"manifest.json").read_text())
    data = {int(d):r for d,r in manifest["rows"].items()}
    check(sorted(data)==[4,6], "Unexpected fixture dimensions")
    check({p.name for p in HERE.glob("*.qasm")}=={r["file"] for r in manifest["programs"]}, "Unexpected files")
    laws = {}
    peak = 0.
    angles = dict(partial=pi/3,max=pi/2)
    for r in manifest["programs"]:
        d,j,setting,flip = r["d"],r["index"],r["setting"],r["flip"]
        name = f"d{d}_r{j}_{setting}_f{flip}.qasm"
        check(name==r["file"] and data[d][j]==r["row"] and angles[setting]==r["angle"], "Metadata mismatch")
        text = (HERE/name).read_bytes()
        check(hashlib.sha256(text).hexdigest()==r["sha256"], "Digest mismatch")
        p,width,gates = replay(text.decode("ascii"))
        mark = int(setting=="partial")
        check(width==d*(1+mark) and gates==Counter(cx=d-1+2*d*mark, h=d+1, z=r["row"].count("1")+flip, ry=2*d*mark), "Gate counts")
        coeff = (-1)**(flip+r["row"].count("1"))*sin(angles[setting])**d
        peak = max(peak,maxerr(p,law(d,coeff)))
        check((d,j,setting,flip) not in laws, "Duplicate file")
        laws[d,j,setting,flip]=p
    check(len(laws)==32, "Expected 32 circuits")
    for d,rows in data.items():
        mu = fsum((-1)**s.count("1") for s in rows)/len(rows)
        check(mu=={4:.5,6:-.5}[d], "Unexpected empirical moment")
        for setting,t in angles.items():
            p,f = (mean([laws[d,j,setting,phase] for j in range(len(rows))]) for phase in (0,1))
            mixed = mean([p,f])
            uniform = law(d,0.)
            a = mu*sin(t)**d
            peak = max(peak,maxerr(p,law(d,a)),maxerr(mixed,uniform),abs(tv(p,mixed)-abs(a)/2))
            # All proper nonempty subset moments vanish. The full moment equals a.
            for mask in range(1,1<<d):
                moment = fsum(parity(y&mask)*w for y,w in enumerate(p))
                peak=max(peak,abs(moment-(a if mask==(1<<d)-1 else 0.)))
            print(f"d={d} {setting:7s} coefficient={a:+.9f} TV={tv(p,mixed):.9f} H={hellinger(p,mixed):.9f}")
    check(peak<TOL, "Probability or moment comparison failed")
    print(f"Verified {len(laws)} programs. Largest probability, moment or TV error {peak:.3g}.")

if __name__=="__main__":
    main()
