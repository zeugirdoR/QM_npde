"""Uniformly controlled Ry / exact two-reflection implementation of each pulse."""
import numpy as np
from functools import lru_cache
from math import sin,cos,sqrt
from roots import fwht
from transient import uniform

@lru_cache(None)
def gray(k):
    code=np.arange(1<<k)
    code^=code>>1
    if k==0:return code,()
    flips=code^np.roll(code,-1)
    return code,tuple(int(x).bit_length()-1 for x in flips)

def state_angles(vec):
    """Compute signed real amplitude loader. Prefix indices are most significant."""
    m=len(vec).bit_length()-1;v=vec
    layers=[]
    for j in range(m):
        a=v[::2];b=v[1::2]
        alpha=2*np.arctan2(b,a)
        code,flips=gray(m-1-j)
        beta=fwht(alpha)[code]/len(alpha)
        layers.append(beta)
        v=np.hypot(a,b)
    return layers

def prepare(g,layers):
    for j in range(g.m-1,-1,-1):
        _,toggles=gray(g.m-1-j)
        for k,theta in enumerate(layers[j]):
            yield 'ry',theta,(j,)
            if toggles:yield 'cx',None,(j+1+toggles[k],j)

def op(tag,*wires):return tag,None,wires

def inverse(seq):
    return [(op,-theta if theta is not None else None,w) for op,theta,w in seq[::-1]]

def zero_phase(m):
    assert m>=2
    # Flip all bits. Compute AND of first m-1, change sign using final bit.
    setup=[op('x',j) for j in range(m)]+[op('h',m-1)]
    a=0
    for j in range(1,m-1):
        setup.append(op('ccx',a,j,m+j-1));a=m+j-1
    return setup+[op('cx',a,m-1)]+setup[::-1]

def angles(g,seq):
    e=uniform(g)
    return [state_angles(cos(t/2)*e+sin(t/2)*v) for t,v,_ in seq]

def resources(g,pulses):
    return dict(width=2*g.m-2,ry=2*(g.M-1)*pulses,cx=2*(g.M-1)*pulses,
                ccx=4*(g.m-2)*pulses,h=g.m+(2*g.m+4)*pulses,x=4*g.m*pulses)

def gates(g,streams):
    h=[op('h',i) for i in range(g.m)]
    zero=zero_phase(g.m)
    yield from h
    for layers in streams:
        W=list(prepare(g,layers))
        # R_e, R_w in physical time order.
        yield from h
        yield from zero
        yield from h
        yield from inverse(W)
        yield from zero
        yield from W

def qasm(g,streams):
    yield 'OPENQASM 2.0;'
    yield 'include "qelib1.inc";'
    yield f'qreg q[{2*g.m-2}];'
    yield f'creg c[{g.m}];'
    for tag,theta,wires in gates(g,streams):
        if theta is not None:tag+=f'({theta:.19f})'
        yield tag+' '+','.join('q[%d]'%z for z in wires)+';'
    for i in range(g.m):yield f'measure q[{i}] -> c[{i}];'
