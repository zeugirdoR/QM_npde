"""Collision circuits and compiled channel using real loaders and controlled rotations."""
import numpy as np
from functools import lru_cache
from math import pi
from roots import fwht
import bath
from roots import Grid

@lru_cache(None)
def gray(k):
    code=np.arange(1<<k)
    code^=code>>1
    if k==0:return code,()
    flips=code^np.roll(code,-1)
    return code,tuple(int(x).bit_length()-1 for x in flips)

def state_angles(vec):
    """Compute signed real amplitude loader. Prefix indices are most significant."""
    m=len(vec).bit_length()-1;v=vec
    layers=[]
    for j in range(m):
        a=v[::2];b=v[1::2]
        alpha=2*np.arctan2(b,a)
        code,flips=gray(m-1-j)
        beta=fwht(alpha)[code]/len(alpha)
        layers.append(beta)
        v=np.hypot(a,b)
    return layers

def prepare(g,layers):
    for j in range(g.m-1,-1,-1):
        _,toggles=gray(g.m-1-j)
        for k,theta in enumerate(layers[j]):
            yield 'ry',theta,(j,)
            if toggles:yield 'cx',None,(j+1+toggles[k],j)

def op(tag,*wires):return tag,None,wires

def inverse(seq):
    return [(op,-theta if theta is not None else None,w) for op,theta,w in seq[::-1]]

def invfft(reg):
    # QFT convention |x> -> sum_y exp(2 pi i x y/L)|y>/sqrt(L)
    qft=[]
    for j in reversed(range(len(reg))):
        qft.append(op('h',reg[j]))
        for k in reversed(range(j)):
            qft.append(('cu1',pi/2**(j-k),(reg[k],reg[j])))
    for j in range(len(reg)//2):qft.append(op('swap',reg[j],reg[-1-j]))
    return inverse(qft)

def rotate_table(alpha,bits,target):
    # Apply Ry(alpha[x]) on target for the value x on a little-endian control list.
    code,toggles=gray(len(bits))
    for i,t in enumerate(fwht(alpha)[code]/len(alpha)):
        yield 'ry',t,(target,)
        if toggles:yield op('cx',bits[toggles[i]],target)
def lifted(seq,offset):
    return [(tag,a,tuple(i+offset for i in ids)) for tag,a,ids in seq]
def export(width,seq,m):
    yield 'OPENQASM 2.0;'
    yield 'include "qelib1.inc";'
    yield f'qreg q[{width}];'
    yield f'creg c[{m}];'
    for tag,theta,wires in seq:
        if theta is not None:tag+=f'({theta:.19f})'
        yield tag+' '+','.join('q[%d]'%z for z in wires)+';'
    for i in range(m):yield f'measure q[{i}] -> c[{i}];'

@lru_cache(None)
def real_inverse(b,basis):
    # A Gray-ordered row elimination decomposes the orthogonal inverse transform
    # into Givens rotations. Column signs are folded into the input coefficients.
    G=Grid(1,b);n=G.M
    mat=np.column_stack([bath.F(G,basis,e,True) for e in np.eye(n)])
    ids=gray(b)[0]
    elim=[]
    for j in range(n):
        for h in range(n-1,j,-1):
            x,y=map(int,ids[h-1:h+1]);a=mat[x,ids[j]];v=mat[y,ids[j]]
            if abs(v)<1.e-14:continue
            theta=-np.arctan2(v,a)
            other=(x^y).bit_length()-1
            controls=[k for k in range(b) if k!=other]
            word=sum(((x>>k)&1)<<r for r,k in enumerate(controls))
            ang=np.zeros(n//2)
            ang[word]=2*theta*(-1 if (x>>other)&1 else 1)
            elim.extend(rotate_table(ang,controls,other))
            c=np.cos(theta);s=np.sin(theta)
            mat[x],mat[y]=c*mat[x]-s*mat[y],s*mat[x]+c*mat[y]
    sign=np.sign(np.diag(mat))
    assert np.max(abs(mat-np.diag(sign)))<1e-11
    return inverse(elim),sign

def compressed(g,n,key,r=bath.R):
    """Exact dilation of the Poisson-averaged channel for the fitted input.
    The classical host computes the spectral overlap coefficients.
    """
    m=g.m;pilot=bath.pilot(n);basis,cut=key
    if basis=='none':return m,list(prepare(g,state_angles(pilot))),m
    c=bath.F(g,basis,pilot)
    s=bath.survival(abs(c)**2,bath.exposure(g,n.sum(),cut,r),r)
    if basis=='fourier':
        F=sum([invfft(list(range(lo,lo+g.bits))) for lo in range(0,m,g.bits)],[])
        ops=list(prepare(g,state_angles(pilot)))+F;back=inverse(F)
    elif basis=='walsh':
        ops=list(prepare(g,state_angles(c)))
        back=[op('h',i) for i in range(m)]
    else:
        inv,sgn=real_inverse(g.bits,basis)
        sign=np.ones(g.M)
        for j in range(g.d):sign*=sgn[(np.arange(g.M)>>(j*g.bits))&(g.B-1)]
        ops=list(prepare(g,state_angles(c*sign)))
        back=sum([lifted(inv,j*g.bits) for j in range(g.d)],[])
    ops.extend(rotate_table(2*np.arccos(np.clip(s,0,1)),list(range(m)),m))
    for i in range(m):ops.append(op('ccx',m,i,m+1+i))
    return 2*m+1,ops+back,m

def fixed_bath(n,L=2,r=1):
    """Four modes, genuine coherent registers, Walsh basis. Small exact demo.
    r=1 tests whether at least one word matches. r=L tests all words.
    """
    assert L>=2 and r in (1,L)
    g=Grid(2,1)
    load=list(prepare(g,state_angles(bath.pilot(n))))+[op('h',0),op('h',1)]
    gates=sum([lifted(load,2*j) for j in range(L+1)],[])
    eq0=2*(L+1);scratch=eq0+L;flag=scratch+L-2
    comp=[]
    for j in range(L):
        i=2+2*j
        # Compare, retaining the raw words in a reversible encoding.
        comp.extend([op('cx',0,i),op('cx',1,i+1),op('x',i),op('x',i+1),op('ccx',i,i+1,eq0+j)])
    if r==1:comp.extend(op('x',eq0+j) for j in range(L))
    # The all-zero label writes zero even if it fails the threshold. The flag is uncomputed.
    prev=eq0
    for j in range(1,L-1):
        comp.append(op('ccx',prev,eq0+j,scratch+j-1));prev=scratch+j-1
    comp.append(op('ccx',prev,eq0+L-1,flag))
    if r==L:comp.append(op('x',flag))
    gates+=comp+[op('ccx',flag,b,flag+1+b) for b in range(2)]+inverse(comp)
    gates.extend([op('h',0),op('h',1)])
    return flag+3,gates,2
