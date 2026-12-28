"""Apply serialized gates to a state vector. Track temporary reversible ANDs symbolically.
Terminal recording bits carry no phase and are tracked as a function of the computational address.
Do not import the statistical transfer formula here.
"""
from functools import lru_cache
import numpy as np,re
from math import sin,cos,sqrt
from device import parse

@lru_cache(maxsize=192)
def groups(n,mask,t):
    ids=np.arange(n)
    a=ids[(ids&(mask|t))==mask]
    return a,a+t
def run(text):
    lines=text.splitlines()
    assert lines[:2]==['OPENQASM 2.0;','include "qelib1.inc";']
    wires=int(re.fullmatch(r'qreg q\[(\d+)\];',lines[2])[1])
    m=int(re.fullmatch(r'creg c\[(\d+)\];',lines[3])[1])
    assert lines[-m:]==[f'measure q[{i}] -> c[{i}];' for i in range(m)]
    n=(wires-m+1)//2;M=1<<m;N=1<<n
    if n>19:raise ValueError('The check is designed for small instances.')
    raw=[parse(line) for line in lines[4:-m]]
    stop=max(j for j,(_,mask,t,_) in enumerate(raw) if (mask|t)>=M)+1
    tag0=1<<(2*n-1)
    v=np.zeros(N,complex);v[0]=1.
    scratch={};tags=None;ix=np.arange(N)
    def expand(bits):
        res=0
        while bits:
            bit=bits&-bits;bits^=bit
            b=bit if bit<N else scratch[bit]
            assert not (b&res);res|=b
        return res
    for name,mask,t,angle in raw[:stop]:
        if name in ('u1','cu1'):
            bits=expand(mask|t)
            v[groups(N,bits,0)[0]]*=np.exp(1j*angle)
            continue
        ctrl=expand(mask)
        if t>=tag0:
            assert name in ('cx','ccx') and t<tag0*M
            if tags is None:tags=np.zeros(N,dtype=np.int64)
            tags[groups(N,ctrl,0)[0]]^=t//tag0
        elif t>=N:
            assert name=='ccx'
            if t in scratch:assert scratch.pop(t)==ctrl
            else:scratch[t]=ctrl
        else:
            assert not any(b&t for b in scratch.values())
            assert not ctrl&t
            a,b=groups(N,ctrl,t)
            if name in ('x','cx','ccx'):
                v[a],v[b]=v[b],v[a]
                if tags is not None:tags[a],tags[b]=tags[b],tags[a]
            elif name in ('ry','h'):
                assert tags is None and not ctrl
                if name=='h':v[a],v[b]=(v[a]+v[b])/sqrt(2),(v[a]-v[b])/sqrt(2)
                else:
                    c=cos(angle*.5);s=sin(angle*.5)
                    v[a],v[b]=c*v[a]-s*v[b],s*v[a]+c*v[b]
            else:raise ValueError(name)
    assert not scratch and np.array_equal(tags,np.where(ix<M,0,ix%M))
    # Exact unitary of the final, signal-only suffix.
    F=np.eye(M,dtype=complex)
    for name,mask,t,angle in raw[stop:]:
        i,j=groups(M,mask,t)
        if name=='cx':F[i],F[j]=F[j],F[i]
        elif name=='h':F[i],F[j]=(F[i]+F[j])/sqrt(2),(F[i]-F[j])/sqrt(2)
        elif name=='cu1':F[j]*=np.exp(1j*angle)
        else:raise ValueError(name)
    assert abs(F.conj().T@F-np.eye(M)).max()<1.e-11
    # Different work words are orthogonal. Within each nonclean word each mode has
    # a distinct recorded tag, so add its intensity instead of its amplitude.
    amp=F@v[:M];bad=abs(v[M:].reshape(-1,M))**2
    q=abs(amp)**2+abs(F)**2@bad.sum(axis=0)
    assert abs(q.sum()-1)<1.e-9
    return q,amp,float(bad.sum())
