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
def export(ops,m):
    n=1+max(max(s[1:] if s[0] not in ('ry','u1','cu1') else s[2:]) for s in ops)
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{m}];']
    for name,*s in ops:
        if name in ('ry','u1','cu1'):name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(text)+'\n'

def diagonal(w,phi):
    a=np.asarray(phi,float).ravel()
    out=[]
    for j in reversed(range(len(w))):
        L,H=a.reshape(2,-1)
        out+=mux('u1',w[j],w[:j],H-L)
        a=(H+L)/2
    return out
def make(A,ids=None,theta=None):
    D=len(A);m=D.bit_length()-1
    assert 1<<m==D and np.linalg.norm(A)>0
    a=A/np.linalg.norm(A)
    if ids is not None:
        assert len(ids) and theta is not None
        ref=np.zeros(D,complex)
        ref[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
        a=np.r_[a,fwht(ref)/np.sqrt(D)]/np.sqrt(2.)
        m+=1
    w=list(range(m))
    ops=load(w,abs(a)**2)+diagonal(w,np.angle(a))+[('h',j) for j in w]
    return export(ops,m)
def general(g,counts,ids=None,theta=None):
    D=g.M
    a=counts/np.linalg.norm(counts)
    if ids is not None:
        v=np.zeros(D,complex);v[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
        # Before the positive QFT, the known reference alone uses a negative-sign FFT.
        ref=np.fft.fftn(v.reshape((g.B,)*g.d),norm='ortho').ravel()
        a=np.r_[a,ref]/np.sqrt(2.)
    w=list(range(g.m+(ids is not None)))
    ops=load(w,abs(a)**2)+diagonal(w,np.angle(a))
    for j in range(g.d):ops+=qft(w[j*g.bits:(j+1)*g.bits])
    if ids is not None:ops+=[('h',g.m)]
    return export(ops,len(w))
