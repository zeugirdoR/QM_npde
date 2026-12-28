"""Stand-alone statevector interpreter of the serialized elementary gates."""
import numpy as np,re
from math import sqrt,sin,cos
from functools import lru_cache
@lru_cache(maxsize=256)
def blocks(n,targets):
    controls=sum(1<<j for j in targets[:-1]);mask=1<<targets[-1]
    ids=np.arange(1<<n)
    a=ids[(ids&(mask|controls))==controls]
    return a,a+mask
def simulate(text):
    ops=text.splitlines()
    assert ops[:2]==['OPENQASM 2.0;','include "qelib1.inc";']
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',ops[2])[1])
    m=int(re.fullmatch(r'creg c\[(\d+)\];',ops[3])[1])
    if n>19:raise ValueError('Interpreter for small demonstrations only.')
    assert ops[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    v=np.zeros(1<<n,dtype=complex);v[0]=1.
    for op in ops[4:-m]:
        token,wires=op[:-1].split();sites=tuple(map(int,re.findall(r'q\[(\d+)\]',wires)))
        assert len(set(sites))==len(sites) and max(sites)<n
        name=token.split('(')[0]
        assert len(sites)==dict(x=1,h=1,cx=2,ccx=3,ry=1,u1=1,cu1=2)[name]
        a,b=blocks(n,sites)
        if name in ('cx','ccx','x'):v[a],v[b]=v[b],v[a]
        elif name=='h':v[a],v[b]=(v[a]+v[b])/sqrt(2),(v[a]-v[b])/sqrt(2)
        else:
            angle=float(token[token.index('(')+1:-1])
            if name=='ry':
                c,s=cos(.5*angle),sin(.5*angle)
                v[a],v[b]=c*v[a]-s*v[b],s*v[a]+c*v[b]
            elif name in ('u1','cu1'):v[b]*=np.exp(1j*angle)
            else:raise ValueError(op)
    assert abs(np.vdot(v,v)-1)<1.e-10
    return v
