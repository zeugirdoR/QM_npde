#!/usr/bin/env python3
"""Independent state-vector and single-excitation checks. No third-party dependencies."""
from collections import Counter
import hashlib
import json
from math import cos, fsum, pi, sin, sqrt, prod
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TOL = 8e-13
def check(cond,text):
    if not cond:raise ValueError(text)

def peak(x,y):
    check(len(x)==len(y),"Length mismatch")
    return max(abs(a-b) for a,b in zip(x,y))

def run_gates(lines,n,initial=0):
    # Real state-vector simulation in little-endian bit order.
    N=1<<n
    psi=[0.]*N
    psi[initial]=1.
    h=1/sqrt(2.)
    counts=Counter()
    for line in lines:
        m=re.fullmatch(r"cx q\[(\d+)\],q\[(\d+)\];",line)
        if m:
            i,j=map(int,m.groups())
            check(abs(i-j)==1 and i<n and j<n,"Nonlocal CNOT")
            c,b=1<<i,1<<j
            for k in range(N):
                if k&c and not k&b:psi[k],psi[k^b]=psi[k^b],psi[k]
            counts['cx']+=1
            continue
        m=re.fullmatch(r"(h|z|ry\(([^)]+)\)) q\[(\d+)\];",line)
        check(m is not None,"Unknown instruction "+line)
        op,angle,j=m.groups()
        j=int(j)
        check(j<n,"Invalid target")
        b=1<<j
        if op=='h':
            counts['h']+=1
            u,v,w,z=h,h,h,-h
        elif op=='z':
            counts['z']+=1
            u,v,w,z=1.,0.,0.,-1.
        else:
            counts['ry']+=1
            a=float(angle)*.5
            u,v,w,z=cos(a),-sin(a),sin(a),cos(a)
        for start in range(0,N,2*b):
            for k in range(start,start+b):
                x,y=psi[k],psi[k+b]
                psi[k],psi[k+b]=u*x+v*y,w*x+z*y
    return psi,counts

def verify_text(text,row,angles,flip):
    r=len(row)
    lines=text.splitlines()
    check(lines[:5]==["OPENQASM 2.0;",'include "qelib1.inc";',f"qreg q[{r+1}];","creg c[1];","h q[0];"],"Wrong header or launch")
    check(lines[-2:]==[f"h q[{r}];",f"measure q[{r}] -> c[0];"],"Unexpected measurement")
    check(len(lines)==7+6*r+flip,"Wrong program length")
    if flip:check(lines[5]=="z q[0];","Missing phase flip")
    signed=[(-1)**int(bit)*t for bit,t in zip(row,angles)]
    # This comparison uses the full launch including unmatched residual
    # amplitudes at every earlier site, not just the readout probability.
    h=1/sqrt(2.)
    ref=[0.]*(1<<(r+1))
    ref[0]=h
    carry=(-1)**flip*h
    for i,a in enumerate(signed):
        ref[1<<i]=carry*cos(a)
        carry*=sin(a)
    ref[1<<r]=carry
    raw,_=run_gates(lines[4:-2],r+1)
    err=peak(ref,raw)
    psi,c=run_gates(lines[4:-1],r+1)
    check(c==Counter(cx=4*r,ry=2*r,h=2,z=flip),"Gate inventory mismatch")
    ans=[fsum(v*v for v in psi[:1<<r]),fsum(v*v for v in psi[1<<r:])]
    coeff=(-1)**flip*prod(sin(u) for u in signed)
    err=max(err,abs(fsum(ans)-1.),peak(ans,[(1+coeff)/2,(1-coeff)/2]))
    # Check all four basis inputs of every individual rotation.
    for i,a in enumerate(signed):
        j=5+flip+6*i
        ops=[op.replace(f'q[{i}]','q[0]').replace(f'q[{i+1}]','q[1]') for op in lines[j:j+6]]
        c,s=cos(a),sin(a)
        expected=[[1,0,0,0],[0,c,s,0],[0,-s,c,0],[0,0,0,1]]
        for source in range(4):
            vec,_=run_gates(ops,2,source)
            err=max(err,peak(vec,expected[source]))
    return ans,err

def main():
    man=json.loads((HERE/"manifest.json").read_text())
    data={int(k):v for k,v in man["rows"].items()}
    check(sorted(data)==[4,6,8,10],"Unexpected dimensions")
    check({p.name for p in HERE.glob("*.qasm")}=={r["file"] for r in man["programs"]},"File set mismatch")
    angles={"partial":pi/3,"max":pi/2}
    mx=0.
    laws={}
    for x in man["programs"]:
        r,j,s,f=x["r"],x["index"],x["setting"],x["flip"]
        name=f"r{r}_row{j}_{s}_f{f}.qasm"
        check(x["file"]==name and x["row"]==data[r][j] and angles[s]==x["angle"],"Manifest mismatch")
        text=(HERE/name).read_bytes()
        check(hashlib.sha256(text).hexdigest()==x["sha256"],"File digest mismatch")
        p,e=verify_text(text.decode('ascii'),x["row"],[angles[s]]*r,f)
        check((r,j,s,f) not in laws,"Duplicate")
        laws[r,j,s,f]=p
        mx=max(mx,e)
    check(len(laws)==64,"Expected 64 programs")
    for r,rows in data.items():
        mu=fsum((-1)**s.count("1") for s in rows)/len(rows)
        check(mu=={4:.5,6:-.5,8:.5,10:.5}[r],"Wrong input")
        for s,t in angles.items():
            p=[fsum(laws[r,j,s,f][0] for j in range(len(rows)))/len(rows) for f in (0,1)]
            deph=fsum(p)*.5
            a=mu*sin(t)**r
            mx=max(mx,abs(deph-.5),abs(p[0]-(1+a)*.5),abs(p[1]-(1-a)*.5))
            print(f"r={r} {s:7s} p0={p[0]:.10f} p1={1-p[0]:.10f} dephased p0={deph:.10f} TV={abs(p[0]-deph):.10f}")
    check(mx<TOL,"Numerical mismatch")
    print(f"{len(laws)} OpenQASM programs verified. Max error {mx:.3g}.")

if __name__=="__main__":main()
