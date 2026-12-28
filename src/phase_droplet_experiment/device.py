"""Independent simulation of the OpenQASM subset used by phase.py. Wire zero is the low bit."""
from math import cos,sin,sqrt
import numpy as np
from functools import lru_cache
import re
@lru_cache(maxsize=2048)
def gate(op):
    name,w=op[:-1].split();j=tuple(map(int,re.findall(r'q\[(\d+)\]',w)))
    if len(set(j))!=len(j):raise ValueError('Repeated wire')
    if name in ('cx','ccx') and len(j)==len(name):return j,None
    if len(j)!=1:raise ValueError(op)
    if name=='h':u=np.array([[1.,1.],[1.,-1.]])/sqrt(2)
    else:
        t=float(name[3:-1])*.5
        p={'rx':[[0,1],[1,0]],'ry':[[0,-1j],[1j,0]],'rz':[[1,0],[0,-1]]}[name[:2]]
        u=cos(t)*np.eye(2)-1j*sin(t)*np.array(p)
    return j,u
@lru_cache(maxsize=256)
def indices(N,j):
    s=1<<j[-1];idx=np.arange(N)
    m=sum(1<<i for i in j[:-1])
    a=idx[(idx&(m|s))==m]
    return a,a+s
def apply(v,op):
    j,u=gate(op);a,b=indices(len(v),j)
    if u is None:v[a],v[b]=v[b],v[a]
    else:
        x,y=v[a],v[b]
        v[a]=u[0,0]*x+u[0,1]*y;v[b]=u[1,0]*x+u[1,1]*y
def simulate(text,flip=False,detail=False):
    lines=text.splitlines();n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2]).group(1))
    if lines[:2]!=['OPENQASM 2.0;','include "qelib1.inc";'] or lines[3]!='creg c[1];' or lines[-1]!=f'measure q[{n-1}] -> c[0];':raise ValueError('Unexpected format')
    v=np.zeros(1<<n,complex);v[0]=1;h=0;prob=None;purity=None
    for op in lines[4:-1]:
        if op==f'h q[{n-2}];':
            h+=1
            if h==2:
                t=v[:len(v)//2].reshape(2,-1);rho=t@t.conj().T
                purity=float(np.trace(rho@rho).real)
                if flip:v[indices(len(v),(n-2,))[1]]*=-1
        apply(v,op)
        if h==2 and prob is None:prob=float(np.sum(abs(v[indices(len(v),(n-2,))[0]])**2))
    if abs(np.vdot(v,v).real-1)>1.e-11:raise ArithmeticError('Norm drift')
    q=float(np.vdot(v[len(v)//2:],v[len(v)//2:]).real)
    return (q,prob,purity) if detail else q
