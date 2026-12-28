"""Independent sparse state-vector simulator for the serialized gate subset.
All work and tags are simulated. No projection of flags or rejection of shots."""
from math import sin,cos,sqrt
import numpy as np,re
from functools import lru_cache
@lru_cache(maxsize=8192)
def parse(op):
    token,wires=op[:-1].split();path=tuple(map(int,re.findall(r'q\[(\d+)\]',wires)))
    name=token.split('(')[0]
    assert len(path)==len(set(path))=={'x':1,'h':1,'ry':1,'u1':1,'cu1':2,'cx':2,'ccx':3}[name]
    mask=sum(1<<q for q in path[:-1]);t=1<<path[-1]
    a=float(token[token.index('(')+1:-1]) if '(' in token else 0
    return name,mask,t,a
def simulate(text,sparse=False):
    lines=text.splitlines()
    assert lines[:2]==['OPENQASM 2.0;','include "qelib1.inc";']
    n=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2])[1])
    m=int(re.fullmatch(r'creg c\[(\d+)\];',lines[3])[1])
    assert lines[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    v={0:1.+0.j}
    for op in lines[4:-m]:
        name,mask,t,a=parse(op)
        assert (mask|t)<(1<<n)
        if name in ('x','cx','ccx'):
            v={(i^t if (i&mask)==mask else i):z for i,z in v.items()}
        elif name in ('u1','cu1'):
            mask|=t;u=complex(cos(a),sin(a))
            for i in v:
                if (i&mask)==mask:v[i]*=u
        else:
            if name=='ry':c=cos(a/2);s=sin(a/2);b=-s;d=c
            else:c=s=b=1/sqrt(2);d=-c
            out={}
            for i in {j&~t for j in v}:
                x=v.get(i,0j);y=v.get(i|t,0j);u=c*x+b*y;w=s*x+d*y
                if abs(u)>2.e-15:out[i]=u
                if abs(w)>2.e-15:out[i|t]=w
            v=out
    if sparse:
        p={}
        for i,z in v.items():
            k=i% (1<<m)
            p[k]=p.get(k,0.)+abs(z)**2
        assert abs(sum(p.values())-1.)<1.e-10
        return p,v
    p=np.zeros(1<<m)
    for i,z in v.items():p[i%len(p)]+=abs(z)**2
    assert abs(p.sum()-1.)<1.e-10
    return p,v
