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
from base import matching,conjunction,phase0
from math import log,ceil,sqrt

def export(ops,m):
    n=1+max(max(s[1:] if s[0] not in ('ry','u1','cu1') else s[2:]) for s in ops)
    text=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{n}];',f'creg c[{m}];']
    for name,*s in ops:
        if name in ('ry','u1','cu1'):name+=f'({s.pop(0):.17e})'
        text.append(name+' '+','.join(f'q[{j}]' for j in s)+';')
    text.extend(f'measure q[{j}] -> c[{j}];' for j in range(m))
    return '\n'.join(text)+'\n'

def mcx(C,t,work):
    if not C:return [('x',t)]
    if len(C)==1:return [('cx',C[0],t)]
    prep,w=conjunction(C[:-1],work)
    return prep+[('ccx',w,C[-1],t)]+inverse(prep)
def inc(w,C,work):
    return sum([mcx(C+w[:j],w[j],work) for j in range(len(w)-1,-1,-1)],[])
def dot4(row,K,u,search):
    a,b=u;ops=[]
    if search:
        # h=(1,1-2b_1,...,1-2b_r). A row is a classical constant, not a fitted coefficient.
        total=int(sum(row))%4
        ops.extend(('x',u[j]) for j in range(2) if total>>j&1)
        ops.extend(('cx',t,b) for t,x in zip(K,row[1:]) if x%2)
    else:
        for i,x in enumerate(row):
            r,t=K[2*i:2*i+2]
            if x%2:ops+=[('ccx',r,a,b),('cx',r,a),('cx',t,b)]
            if x&2:ops+=[('cx',r,b)]
    return ops
def sweep(rows,K,C,S,u,work,search):
    seq=[]
    for row in rows:
        L=dot4(row,K,u,search)
        seq+=L
        for v,reg in enumerate((C,S,C,S)):
            if search and (sum(row)-v)%2:continue
            X=matching(u,v); step=inc(reg,u,work)
            seq+=X+(step if v<2 else inverse(step))+inverse(X)
        seq+=inverse(L)
    return seq
def weak(C,S,t,limit,work,N):
    # Explicit equality expansion for the small QASM demos. A reversible square/compare
    # can replace this lookup. The table depends only on N and the design threshold.
    L=1<<len(C);seq=[]
    v=min(N,int(sqrt(limit)))
    for a in range(-v,v+1):
        for b in range(-v,v+1):
            if (a+b-N)%2 or abs(a)+abs(b)>N or a*a+b*b>=limit:continue
            x=matching(C+S,(a%L)+L*(b%L))
            seq+=x+mcx(C+S,t,work)+inverse(x)
    return seq
def all_modes(rows,erase=True):
    N,d=rows.shape;m=2*d;w=(2*N).bit_length()
    K=list(range(m));R=list(range(m,2*m));C=list(range(2*m,2*m+w))
    S=[i+w for i in C];t=2*m+2*w;u=[t+1,t+2];work=t+3
    n=np.bincount(rows@(1<<(2*np.arange(d))),minlength=1<<m)
    Q=sum([qft(K[2*i:2*i+2]) for i in range(d)],[])
    L=sweep(rows,K,C,S,u,work,False)
    T=weak(C,S,t,N*log(1<<m),work,N)
    tags=[('ccx',t,i,m+i) for i in K]
    return export(load(K,n)+inverse(Q)+L+T+tags+inverse(T)+(inverse(L) if erase else [])+Q,m)
def rounds(D):
    return max(0,int(np.floor(pi/(4*np.arcsin(1/sqrt(D))))))
def search_model(rows,limit,iters=None):
    # Measure candidate, validity bit and signed counters. The parity total E is
    # independent of b and can be counted on input. Unmarked means return uniform.
    N,d=rows.shape;r=d-1;w=(2*N).bit_length()
    K=list(range(r));t=r;C=list(range(r+1,r+1+w));S=[i+w for i in C]
    m=r+1+2*w;u=[m,m+1];work=m+2
    L=sweep(rows,K,C,S,u,work,True)
    T=[('x',t)]+weak(C,S,t,limit,work,N)
    H=[('h',i) for i in K]
    A=L+T
    step=A+[('u1',pi,t)]+inverse(A)+H+phase0(K,pi,work)+H
    if iters is None:iters=rounds(1<<r)
    return export(H+step*iters+A,m)

def schedule(D,L=4):
    if D<L:raise ValueError('Capacity exceeds dictionary')
    return [int(np.floor(pi/(4*np.arcsin(sqrt(j/D))))) for j in range(L,0,-1)]
def memory(rows,limit,L=4):
    """Unmeasured history controls later searches. All final candidate, flag and count bits are output."""
    N,d=rows.shape;r=d-1;w=(2*N).bit_length()
    size=r+1+2*w;m=L*size;u=[m,m+1];work=m+2
    prior=[];ops=[]
    for a,iters in enumerate(schedule(1<<r,L)):
        k=a*size;K=list(range(k,k+r));t=k+r;C=list(range(t+1,t+1+w));S=[i+w for i in C]
        A=sweep(rows,K,C,S,u,work,True)+[('x',t)]+weak(C,S,t,limit,work,N)
        for J,valid in prior:
            eq=[('cx',j,l) for j,l in zip(J,K)]+matching(K,0)
            A+=eq+mcx([valid]+K,t,work)+inverse(eq)
        H=[('h',i) for i in K]
        step=A+[('u1',pi,t)]+inverse(A)+H+phase0(K,pi,work)+H
        ops+=H+step*iters+A
        prior.append((K,t))
    return export(ops,m)
