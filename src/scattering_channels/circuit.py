"""Compile in the relative-position frame. The last modular sum restores lab coordinates."""
import numpy as np
from math import pi,sqrt,atan2,sin,cos
from collections import Counter
from base import inverse,select_y
from channels import local
def rootprep(n,reg,work):
    # Descending prefixes. A zero-mass branch is skipped.
    x=np.asarray(n,dtype=float);out=[]
    for j in reversed(range(len(reg))):
        groups=x.reshape(-1,2,1<<j).sum(axis=2)
        for key,(lo,hi) in enumerate(groups):
            if hi<=0:continue
            ang=2*atan2(sqrt(hi),sqrt(lo))
            if j==len(reg)-1:out.append(('ry',ang,reg[j]))
            else:out+=select_y(list(reg[j+1:]),key,reg[j],ang,work)
    return out
def mcx(ctrl,t,work):
    if len(ctrl)==1:return [('cx',ctrl[0],t)]
    if len(ctrl)==2:return [('ccx',*ctrl,t)]
    pre=[('ccx',ctrl[0],ctrl[1],work)]
    for j in range(2,len(ctrl)-1):pre.append(('ccx',work+j-2,ctrl[j],work+j-1))
    return pre+[('ccx',work+len(ctrl)-3,ctrl[-1],t)]+inverse(pre)
def total(g,p,q,work):
    # Add p into q on each cyclic coordinate independently.
    seq=[]
    for k in range(0,g.m,g.bits):
        for i in range(k,k+g.bits):
            for j in reversed(range(i,k+g.bits)):
                seq+=mcx([p[i]]+q[i:j],q[j],work)
    return seq
def twolevel(reg,i,j,angle,work):
    # Map i,j to a common control pattern and target 0,1, rotate, and restore.
    diff=i^j;t=diff.bit_length()-1
    a=[('cx',reg[t],r) for k,r in enumerate(reg) if k!=t and (diff>>k)&1]
    if (i>>t)&1:a+=[('x',reg[t])]
    controls=reg[:t]+reg[t+1:]
    idx=i^(diff if (i>>t)&1 else 0)
    key=(idx&((1<<t)-1))|((idx>>(t+1))<<t)
    return a+select_y(controls,key,reg[t],angle,work)+inverse(a)
def isometry(reg,t,work):
    a=local(1<<len(reg),t).copy();seq=[]
    for j in range(2):
        for i in reversed(range(j+1,len(a))):
            if abs(a[i,j])<1.e-16:continue
            ph=atan2(-a[i,j],a[j,j])
            a[[j,i]]=np.array([[cos(ph),-sin(ph)],[sin(ph),cos(ph)]])@a[[j,i]]
            seq+=twolevel(reg,j,i,2*ph,work)
        if a[j,j]<0:
            a[[j,-1]]*=-1;seq+=twolevel(reg,j,len(a)-1,2*pi,work)
    assert np.max(abs(a-np.eye(len(a),2)))<1.e-12
    return inverse(seq)
def kernelops(g,t,ops,work):
    out=[]
    for i,j,theta in ops:
        u=i*g.bits;v=j*g.bits
        out+=[('h',v),('cx',v,u),('ry',2*theta,u),('cx',v,u),('h',v)]
    for i in range(g.d):out+=isometry(list(range(i*g.bits,(i+1)*g.bits)),t,work)
    return out
def build(g,n,t,ops,only_kernel=False):
    if only_kernel:return kernelops(g,t,ops,g.m)
    x=list(range(g.m));y=list(range(g.m,2*g.m));work=2*g.m
    return rootprep(n,y,work)+kernelops(g,t,ops,work)+total(g,y,x,work)

def export(g,n,t,ops,only_kernel=False):
    gates=build(g,n,t,ops,only_kernel)
    nq=max([g.m-1]+[max(op[2:] if op[0]=='ry' else op[1:]) for op in gates])+1
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{nq}];',f'creg c[{g.m}];']
    for name,*s in gates:
        if name=='ry':name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(g.m))
    return '\n'.join(text)+'\n'
