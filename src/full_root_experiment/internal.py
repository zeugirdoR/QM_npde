"""Raw-address control with reversible counters. No host occurrence counts in program synthesis."""
from pathlib import Path
import numpy as np
from math import atan2,sqrt,pi
from collections import Counter
import model,gates,device
from roots import Grid

def inc(w,work):
    out=[]
    for j in range(len(w)-1,0,-1):
        prep,t=gates.conjunction(w[:j],work)
        out+=prep+[('cx',t,w[j])]+gates.inverse(prep)
    return out+[('x',w[0])]
def export(g,z,t,levels=0,raw=False):
    # Counts are binary registers, incremented on every visit. Emit all possible count cases.
    N=len(z);h=N.bit_length()
    work=g.m+g.d+1;first=work+max(work-1,g.m+h-1)
    nq=first+h*g.M;seq=[];increments=[]
    def bank(x):return list(range(first+x*h,first+(x+1)*h))
    for i,x in enumerate(z):
        u=N-i;b=bank(x)
        a=[('cx',g.m,j) for j in range(g.m) if (x>>j)&1]
        seq+=a
        for c in range(i+1):
            angle=atan2(sqrt(c+1),sqrt(u-1))-atan2(sqrt(c),sqrt(u))
            seq+=gates.select_y(list(range(g.m))+b,c<<g.m,g.m,2*angle,work)
        seq+=gates.inverse(a)
        add=inc(b,work);increments+=add;seq+=add
    seq+=[('x',g.m)]+gates.inverse(increments)
    if not raw:
        for i,flag in enumerate(range(g.m+1,work)):
            w=list(range(i*g.bits,(i+1)*g.bits));F=gates.qft(w);seq+=F
            for k,a in enumerate(model.gains(g.B,t)):
                seq+=gates.select_y(w,k,flag,2*np.arccos(a),work)
            seq+=gates.inverse(F)
        for _ in range(levels):
            seq=seq+gates.phase0(list(range(g.m+1,work)),pi/3,work)+gates.inverse(seq)+gates.phase0(list(range(work)),pi/3,work)+seq
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{nq}];',f'creg c[{g.m}];']
    for name,*s in seq:
        if name in ('ry','cu1','u1'):name+=f'({s.pop(0):.17e})'
        lines.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    lines.extend(f'measure q[{i}] -> c[{i}];' for i in range(g.m))
    return '\n'.join(lines)+'\n'
def check(write=True):
    g=Grid(2,1);z=[0,0,3];t=.13
    b=model.amplitudes(g,np.bincount(z,minlength=g.M))
    for raw,lev in [(True,0),(False,1)]:
        text=export(g,z,t,lev,raw)
        name='counter_raw' if raw else 'counter_filtered'
        path=Path('demo')/(name+'.qasm')
        if write:path.write_text(text)
        else:assert path.read_text()==text
        data=device.simulate(text).reshape(-1,4,2,4)
        target=b.ravel()**2 if raw else model.fixed(model.packet(g,b,t),lev)
        err=max(abs((abs(data)**2).sum(axis=(0,1,2))-target))
        junk=1.-np.sum(abs(data[0,:,0])**2)
        assert abs(junk)<1.e-11 and err<1.e-11
        if raw:assert max(abs(data[0,0,0]-b.ravel()))<1.e-11
        print(name,text.splitlines()[2],len(text.splitlines())-6,'unitary gates, max probability error',err,'scratch and marker leakage',abs(junk))
if __name__=='__main__':check()
