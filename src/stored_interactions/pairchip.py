"""OpenQASM 2 with two data memories and, for coefficient readout, a phase control.
Logical addresses are little endian. Only left and optional control are measured."""
import numpy as np
from math import pi
from base import phase0,inverse,qft,select_y
import chip
from roots import fwht
import dynamics as dy

def prep(w,a):
    return chip.load(w,abs(a)**2)+chip.diagonal(w,np.angle(a))
def mixop(w,pair,g=None):
    if g is None:
        return [('h',i) for i in w]+([('u1',-pi/2,w[0]),('h',w[0])] if pair else [])
    assert not pair
    return sum([qft(w[j*g.bits:(j+1)*g.bits]) for j in range(g.d)],[])
def collide(U,V,t,kind,work):
    xor=[('cx',u,v) for u,v in zip(U,V)]
    if kind in ('detune_turn','turn_detune'):
        v=V+([] if t is None else [t])
        rotate=select_y(v,0,U[0],-pi/2,work)
        f=[('x',U[0])]
        detune=phase0(v+[U[0]],-pi/2,work)
        phase=detune+rotate if kind=='detune_turn' else rotate+detune
    elif kind=='transfer':phase=select_y(V+([] if t is None else [t]),0,U[0],-pi/2,work)
    elif kind=='equal':phase=phase0(V+([] if t is None else [t]),pi,work)
    elif kind=='far':
        # Global factor of -i on the interacting branch matters against the reference!
        if t is None:phase=[('u1',pi/len(U),v) for v in V]
        else:phase=[('x',t),('u1',-pi/2,t)]+[('cu1',pi/len(U),t,v) for v in V]+[('x',t)]
    else:raise ValueError(kind)
    return xor+phase+inverse(xor)
def compile_pair(A,kind,L,rev=False,pair=False,ids=None,theta=None,g=None):
    D=len(A);m=D.bit_length()-1
    assert 1<<m==D and np.linalg.norm(A)>0
    phase=ids is not None
    M=m+int(phase);t=m if phase else None
    U=list(range(m));V=list(range(M,M+m));work=M+m
    a=A/np.linalg.norm(A)
    def load(w):return prep(w,a)+mixop(w,pair,g)
    if phase:
        r=np.zeros(D,complex);r[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
        if g is None:
            if pair:r=dy.mix(r,True)
            ref=fwht(r)/np.sqrt(D)
        else:ref=np.fft.fftn(r.reshape((g.B,)*g.d),norm='ortho').ravel()
        gates=prep(U+[t],np.r_[a,ref]/np.sqrt(2))+mixop(U,pair,g)
    else:gates=load(U)
    if L:
        gates+=load(V)
        R=[]
        for w in (U,V):
            W=load(w)
            R+=inverse(W)+phase0(w+([t] if phase else []),pi,work)+W
        C=collide(U,V,t,kind,work)
        gates+=(R+C if rev else C+R)*L
    if phase:gates+=[('h',t)]
    return chip.export(gates,M)
def gatecounts(code):
    from collections import Counter
    import re
    lines=code.splitlines();n=int(re.search(r'\d+',lines[2]).group());m=int(re.search(r'\d+',lines[3]).group())
    return dict(wires=n,counts=dict(Counter(x.split('(')[0].split()[0] for x in lines[4:-m])))
