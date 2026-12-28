"""Independent elementary-gate replay of the serialized QASM. No network or SDK."""
from math import pi,sqrt,sin,cos
import re
from pathlib import Path
import numpy as np
import quantum as q, bath
from roots import Grid

def parse(lines):
    n=int(re.findall(r'\d+',lines[2])[0]);gates=[];regs=[]
    for entry in lines[4:]:
        q=tuple(map(int,re.findall(r'q\[(\d+)\]',entry)))
        if entry.startswith('measure'):
            regs.append(q[0]);continue
        tag=entry.split()[0]
        u=None
        if '(' in tag:
            tag,v=tag.split('(')
            u=float(v[:-1])
        gates.append((tag,u,q))
    return n,gates,regs

def simulate(lines):
    n,seq,read=parse(lines)
    idx=np.arange(1<<n)
    vec=np.zeros(len(idx),complex);vec[0]=1
    arrays={}
    for tag,u,w in seq:
        if (tag,w) not in arrays:
            bits=[(idx>>i)&1 for i in w]
            if tag in ('x','cx','ccx','ry','h'):
                ii=idx[(bits[-1]==0)&np.all(np.stack(bits[:-1]+[np.ones_like(idx)]),axis=0)]
                jj=ii+(1<<w[-1])
            elif tag=='u1':ii=idx[bits[0]==1];jj=None
            elif tag in ('cz','cu1'):
                ii=idx[bits[0]*bits[1]==1];jj=None
            elif tag=='swap':
                ii=idx[(bits[0]==0)&(bits[1]==1)]
                jj=ii+(1<<w[0])-(1<<w[1])
            else:raise ValueError(tag)
            arrays[tag,w]=(ii,jj)
        i,j=arrays[tag,w]
        if tag=='ry':
            c=cos(u/2);s=sin(u/2)
            vec[i],vec[j]=c*vec[i]-s*vec[j],s*vec[i]+c*vec[j]
        elif tag=='h':
            vec[i],vec[j]=(vec[i]+vec[j])/sqrt(2.),(vec[i]-vec[j])/sqrt(2.)
        elif tag in ('cz','cu1','u1'):vec[i]*=-1 if tag=='cz' else np.exp(1j*u)
        else:vec[i],vec[j]=vec[j],vec[i]
    assert abs(np.linalg.norm(vec)-1)<1e-10
    label=sum(((idx>>q)&1)<<j for j,q in enumerate(read))
    return np.bincount(label,weights=abs(vec)**2,minlength=1<<len(read)),vec

