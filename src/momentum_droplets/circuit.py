"""Compact OpenQASM 2 preparation and K-selective interaction in relative coordinates."""
from math import pi
from collections import Counter
import numpy as np
from base import inverse,qft
from roots import fwht

def mux(name,target,controls,angles):
    """Uniformly controlled rotation by Gray sequence. u1 implements Rz up to global phase."""
    N=1<<len(controls)
    if len(angles)!=N:raise ValueError('Angle table size mismatch')
    if N==1:return [(name,float(angles[0]),target)]
    z=fwht(np.asarray(angles,dtype=float))/N
    ops=[]
    for k in range(N):
        a=k^(k>>1);i=(k+1)%N;b=i^(i>>1)
        if abs(z[a])>1.e-16:ops.append((name,z[a],target))
        ops.append(('cx',controls[(a^b).bit_length()-1],target))
    return ops

def load(w,n):
    ans=[]
    for j in reversed(range(len(w))):
        p=np.array(n,float).reshape(-1,2,1<<j).sum(2)
        phi=2*np.arctan2(np.sqrt(p[:,1]),np.sqrt(p[:,0]))
        ans+=mux('ry',w[j],w[j+1:],phi)
    return ans
def diagonal(w,phi):
    a=np.asarray(phi,float).ravel()
    out=[]
    for j in reversed(range(len(w))):
        L,H=a.reshape(2,-1)
        out+=mux('u1',w[j],w[:j],H-L)
        a=(H+L)/2
    return out
def stages(g,tags):
    m=g.m;w=list(range(m));p=abs(tags)**2
    assert p.shape==(g.M,4) and np.max(abs(p.sum(1)-1))<1.e-10
    U=p.reshape(-1,2,2).sum(2)
    V=p.reshape(-1,2,2).transpose(1,0,2).reshape(-1,2)
    first=mux('ry',m+1,w,2*np.arctan2(np.sqrt(U[:,1]),np.sqrt(U[:,0])))
    second=mux('ry',m,w+[m+1],2*np.arctan2(np.sqrt(V[:,1]),np.sqrt(V[:,0])))
    phases=diagonal(w+[m,m+1],np.angle(tags.T.copy()))
    return [first,second,phases]
def build(g,n,tags,reverse=False):
    w=list(range(g.m))
    Q=[i for j in range(g.d) for i in qft(w[g.bits*j:g.bits*(j+1)])]
    parts=stages(g,tags)
    if reverse:parts.reverse()
    return load(w,n)+inverse(Q)+sum(parts,[])+Q
def export(g,n,tags,reverse=False):
    gates=build(g,n,tags,reverse)
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{g.m+2}];',f'creg c[{g.m}];']
    for name,*s in gates:
        if name in ('ry','u1','cu1'):name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(g.m))
    return '\n'.join(text)+'\n'
