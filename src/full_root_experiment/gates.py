"""Explicit OpenQASM 2 synthesis. Address, marker, flags, clean conjunction workspace."""
from math import pi,acos
import numpy as np
import model
from roots import Grid

def inverse(seq):
    return [(name,-s[0],*s[1:]) if name in ('ry','cu1','u1') else (name,*s) for name,*s in reversed(seq)]
def conjunction(controls,work):
    if not controls:raise ValueError('Use at least one control')
    seq=[];prev=controls[0]
    for j,t in enumerate(controls[1:]):
        seq.append(('ccx',prev,t,work+j));prev=work+j
    return seq,prev
def matching(controls,value):
    return [('x',j) for i,j in enumerate(controls) if not (value>>i)&1]
def select_y(controls,value,target,angle,work):
    if abs(angle)<1.e-15:return []
    a=matching(controls,value);prep,t=conjunction(controls,work)
    return a+prep+[('ry',angle/2,target),('cx',t,target),('ry',-angle/2,target),('cx',t,target)]+inverse(prep)+inverse(a)
def phase0(controls,phi,work):
    a=matching(controls,0);prep,t=conjunction(controls,work)
    return a+prep+[('u1',phi,t)]+inverse(prep)+inverse(a)
def qft(w):
    seq=[]
    for j in reversed(range(len(w))):
        seq.append(('h',w[j]))
        for k in range(j-1,-1,-1):seq.append(('cu1',pi/2**(j-k),w[k],w[j]))
    for i in range(len(w)//2):
        a,b=w[i],w[-1-i];seq+=[('cx',a,b),('cx',b,a),('cx',a,b)]
    return seq
def update(g,x,theta):
    a=[('cx',g.m,j) for j in range(g.m) if (x>>j)&1]
    return a+select_y(list(range(g.m)),0,g.m,2*theta,g.m+1+g.d)+inverse(a)
def compile_ops(g,ids,t,mode='fixed',levels=2):
    ids=list(map(int,ids))
    if not ids or min(ids)<0 or max(ids)>=g.M or t<0:raise ValueError('Invalid example')
    if mode not in ('raw','exact','fixed'):raise ValueError(mode)
    if not isinstance(levels,int) or levels<0:raise ValueError(levels)
    work=g.m+1+g.d
    flags=list(range(g.m+1,work))
    base=[]
    for x,angle in model.pulses(ids):base.extend(update(g,x,angle))
    base.append(('x',g.m))
    if mode=='raw':return base
    scale=1.;j=0
    if mode=='exact':
        p=model.filtered(g,model.amplitudes(g,np.bincount(ids,minlength=g.M)),t)[1]
        j,scale=model.exact_schedule(p)
    for i,flag in enumerate(flags):
        controls=list(range(i*g.bits,(i+1)*g.bits))
        F=qft(controls);base+=F
        for k,a in enumerate(model.gains(g.B,t)):
            base+=select_y(controls,k,flag,2*acos(min(1.,a*(scale if i==0 else 1.))),work)
        base+=inverse(F)
    out=base.copy()
    phi=pi if mode=='exact' else pi/3
    good=phase0(flags,phi,work);source=phase0(list(range(work)),phi,work)
    if mode=='exact':
        for _ in range(j):out+=good+inverse(base)+source+base
    else:
        for _ in range(levels):out=out+good+inverse(out)+source+out
    return out
def export(g,ids,t,mode='fixed',levels=2):
    ops=compile_ops(g,ids,t,mode,levels)
    nq=2*(g.m+1+g.d)-1
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{nq}];',f'creg c[{g.m}];']
    for name,*s in ops:
        if name in ('ry','cu1','u1'):name+=f'({s.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(g.m))
    return '\n'.join(lines)+'\n'
