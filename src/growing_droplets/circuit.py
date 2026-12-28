"""One-dimensional nearest-neighbor implementation of learned SO(4) gates."""
import numpy as np
from math import atan2,cos,sin
from pathlib import Path
from collections import Counter
import local

def planes(G):
    # QR on a Gray-ordered basis makes adjacent rows differ in exactly one bit.
    assert np.linalg.norm(G.T@G-np.eye(4))<2.e-10 and np.linalg.det(G)>0
    ids=(0,1,3,2);x=G.copy();elimination=[]
    for col in range(3):
        for j in range(3,col,-1):
            a,b=ids[j-1:j+1]
            t=atan2(-x[b,ids[col]],x[a,ids[col]])
            c=cos(t);s=sin(t)
            x[a],x[b]=c*x[a]-s*x[b],s*x[a]+c*x[b]
            elimination.append((a,b,-t))
    assert np.max(abs(x-np.eye(4)))<1.e-10
    return elimination[::-1]

def compile_gates(g,seq):
    ops=[('h',None,(j+1,)) for j in range(g.m)]
    for t,(j,G) in enumerate(seq):
        if t and j<seq[t-1][0]:ops.append(('swap',None,(j,j+1)))
        for a,b,theta in planes(G):
            target=(a^b).bit_length()-1;ctrl=1-target
            if (a>>target)&1:theta=-theta
            T=j+target;C=j+ctrl
            if not ((a>>ctrl)&1):ops.append(('x',None,(C,)))
            ops.extend([('ry',theta,(T,)),('cx',None,(C,T)),('ry',-theta,(T,)),('cx',None,(C,T))])
            if not ((a>>ctrl)&1):ops.append(('x',None,(C,)))
        if t+1<len(seq) and seq[t+1][0]>j:ops.append(('swap',None,(j,j+1)))
    assert all(len(bits)==1 or abs(bits[0]-bits[1])==1 for k,a,bits in ops)
    return ops

def export(g,seq):
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{g.m+1}];',f'creg c[{g.m}];']
    for op,a,bits in compile_gates(g,seq):
        if a is not None:op+=f'({a:.19f})'
        lines.append(op+' '+','.join(f'q[{j}]' for j in bits)+';')
    for j in range(g.m):lines.append(f'measure q[{j+1}] -> c[{j}];')
    return lines
