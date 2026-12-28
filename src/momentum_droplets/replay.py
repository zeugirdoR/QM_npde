"""Dense replay of every OpenQASM gate. Independent of the statistical fitting and FFT code."""
import re,numpy as np
from math import sqrt,cos,sin
from device import parse
def run(text):
    lines=text.splitlines()
    assert lines[:2]==['OPENQASM 2.0;','include "qelib1.inc";']
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2])[1])
    m=int(re.fullmatch(r'creg c\[(\d+)\];',lines[3])[1])
    assert lines[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    N=1<<n;idx=np.arange(N)
    v=np.zeros(N,complex);v[0]=1.
    cache={}
    for gate in lines[4:-m]:
        name,mask,target,phi=parse(gate)
        key=mask,target
        if key not in cache:
            k=idx[(idx&(mask|target))==mask];cache[key]=k,k+target
        lo,hi=cache[key]
        if name in ('u1','cu1'):v[hi]*=complex(cos(phi),sin(phi))
        elif name=='cx':v[lo],v[hi]=v[hi],v[lo]
        else:
            if name=='ry':c=cos(phi/2);s=sin(phi/2);b=-s;d=c
            elif name=='h':c=s=b=1/sqrt(2);d=-c
            else:raise ValueError(name)
            p,q=v[lo],v[hi];v[lo]=c*p+b*q;v[hi]=s*p+d*q
    W=v.reshape(-1,1<<m).T
    return (abs(W)**2).sum(axis=1),W
