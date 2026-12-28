"""One coin qubit for the antisymmetric eigenspace, one enable flag for off-diagonal pairs."""
import numpy as np
from base import inverse,conjunction,phase0
import chip
from pairchip import prep,mixop,gatecounts
from roots import fwht
import overlap as o
def mcx(C,t,work):
    if not C:return [('x',t)]
    if len(C)==1:return [('cx',C[0],t)]
    pre,x=conjunction(C[:-1],work)
    return pre+[('ccx',x,C[-1],t)]+inverse(pre)
def increment(w,work):
    return sum([mcx(w[:i],w[i],work) for i in reversed(range(len(w)))],[])
def conditional(U,V,coin,pulse,work):
    op=[]
    for w in [U,V]:
        if pulse=='B':
            s=increment(w,work)
            op+=s+[('cx',coin,w[0])]+inverse(s)
        else:op+=[('cx',coin,w[0 if pulse=='A' else pulse])]
    return [('h',coin)]+op+[('h',coin)]
def scatter(U,V,t,seq,work):
    enable=work;coin=work+1;work+=2
    diff=[('cx',i,j) for i,j in zip(U,V)]+[('x',j) for j in V]
    if t is not None:diff+=[('x',t)]
    start=[('x',enable)]+([] if t is None else [('cx',t,enable)])
    start+=diff+mcx(V+([] if t is None else [t]),enable,work)+inverse(diff)
    ops=start.copy()
    for p,theta in seq:
        rot=conditional(U,V,coin,p,work)
        ops+=rot+[('cu1',-theta,enable,coin)]+inverse(rot)
    return ops+inverse(start)
def compile(A,mode='AB',ids=None,theta=None,g=None,reflect=True):
    D=len(A);m=D.bit_length()-1
    assert 1<<m==D and np.linalg.norm(A)>0
    seq=o.sequence(mode,m)
    M=m+int(ids is not None);t=m if ids is not None else None
    U=list(range(m));V=list(range(M,M+m));work=M+m
    a=A/np.linalg.norm(A)
    def load(w):return prep(w,a)+mixop(w,False,g)
    if ids is not None:
        r=np.zeros(D,complex);r[ids]=np.exp(1j*theta)/np.sqrt(len(ids))
        if g is None:ref=fwht(r)/np.sqrt(D)
        else:ref=np.fft.fftn(r.reshape((g.B,)*g.d),norm='ortho').ravel()
        gates=prep(U+[t],np.r_[a,ref]/np.sqrt(2))+mixop(U,False,g)
    else:gates=load(U)
    if seq:
        gates+=load(V)+scatter(U,V,t,seq,work)
        if reflect:
            for w in (U,V):
                W=load(w)
                gates+=inverse(W)+phase0(w+([t] if t is not None else []),np.pi,work)+W
    if t is not None:gates+=[('h',t)]
    return chip.export(gates,M)
