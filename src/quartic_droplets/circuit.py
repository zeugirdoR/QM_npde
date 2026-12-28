"""OpenQASM 2 compilation. First m wires encode the output, low-order coordinate first."""
from math import pi,sqrt,atan2
from collections import Counter
import numpy as np
from base import inverse,select_y,matching,qft
from roots import Grid
import pair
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
def axes(g,reg):
    return [op for i in range(g.d) for op in qft(reg[g.bits*i:g.bits*(i+1)])]
def mcx(ctrl,t,work):
    if len(ctrl)==1:return [('cx',ctrl[0],t)]
    if len(ctrl)==2:return [('ccx',*ctrl,t)]
    pre=[('ccx',ctrl[0],ctrl[1],work)]
    for j in range(2,len(ctrl)-1):pre.append(('ccx',work+j-2,ctrl[j],work+j-1))
    return pre+[('ccx',work+len(ctrl)-3,ctrl[-1],t)]+inverse(pre)
def flag(reg,mask,t,work):
    m=np.asarray(mask,bool)
    out=[]
    if m.sum()>len(m)//2:
        out=[('x',t)];m=~m
    for k in np.flatnonzero(m):
        a=matching(reg,int(k));out+=a+mcx(reg,t,work)+inverse(a)
    return out
def exchange(p,q,mask,theta,work):
    u,v=work-2,work-1
    front=flag(p,mask,u,work)+flag(q,mask,v,work)+[('cx',u,v)]
    for i,j in zip(p,q):front+=[('cx',i,j),('ccx',u,j,i),('cx',i,j)]
    return front+select_y([v],1,u,2*theta,work)+inverse(front)
def total(g,p,q,work):
    # Add p into q on each cyclic coordinate independently.
    seq=[]
    for k in range(0,g.m,g.bits):
        for i in range(k,k+g.bits):
            for j in reversed(range(i,k+g.bits)):
                seq+=mcx([p[i]]+q[i:j],q[j],work)
    return seq
def pivot(p,q,work):
    # Given nonzero K in q, linear reversible transform T_K maps K to 1 and 0 to 0.
    seq=[]
    for j in range(1,len(p)):
        a=[('x',i) for i in q[:j]]
        seq+=a+mcx(q[:j+1]+[p[j]],p[0],work)+inverse(a)
    for j in range(1,len(p)):
        seq+=[('ccx',q[j],p[0],p[j])]
    return seq
def bright(p,work):
    # Maps 2 to the uniform superposition of integers 2..M-1 and fixes 0.
    seq=[]
    for j in reversed(range(2,len(p))):
        angle=2*atan2(sqrt(1<<(j-1)),sqrt((1<<(j-1))-1))
        a=[('cx',p[j],p[1])]
        seq+=a+select_y([p[1]],1,p[j],angle,work)+inverse(a)
    for t in range(len(p)-1):
        for j in range(t+1,len(p)):seq+=select_y([p[j]],1,p[t],pi/2,work)
    return seq
def scatter(g,p,q,beta,work):
    front=total(g,p,q,work)+pivot(p,q,work)+inverse(bright(p,work))
    ctrl=p[:1]+p[2:]
    rot=select_y(ctrl,0,p[1],-2*beta,work)+select_y(ctrl+q,0,p[1],2*beta,work)
    return front+rot+inverse(front)
def build(g,n,mask,layers):
    if g.m<2 or len(n)!=g.M or np.any(np.array(n)<0) or sum(n)<=0:raise ValueError('Use m >= 2 and valid counts')
    m=g.m;p=list(range(m));q=list(range(m,2*m));work=2*m+2
    ops=rootprep(n,p,work)+rootprep(n,q,work)+axes(g,p)+axes(g,q)
    for k,ang in layers:
        if k=='E':ops+=exchange(p,q,mask,ang,work)
        elif k=='S':ops+=scatter(g,p,q,ang,work)
        else:raise ValueError(k)
    return ops+inverse(axes(g,p))
def export(g,n,mask,layers):
    ops=build(g,n,mask,layers)
    nq=max(max(op[2:] if op[0] in ('ry','u1','cu1') else op[1:]) for op in ops)+1
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{nq}];',f'creg c[{g.m}];']
    for name,*s in ops:
        if name in ('ry','u1','cu1'):name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(g.m))
    return '\n'.join(text)+'\n'
def primary(g,n,reverse=False):
    v,l,keep=pair.spectral(g,n)
    _,info=pair.apply(v,l,g.M)
    pulses=[('E',pi/4),('S',info['beta'])]
    return export(g,n,keep,pulses[::-1] if reverse else pulses)
