"""Hellinger pilots, unequal feature drives, coherent overlap control and unconditional readout."""
from math import pi,cos,sin,sqrt,asin,comb
from functools import lru_cache
import numpy as np

M=16
K=4
D=3
def theta(p):return np.arcsin(np.sqrt(p))
def gains(n):return M/(np.asarray(n)+M)
def feature(t,width=K,depth=D):
    """Ordered gates. Qubit zero is least significant in the state-vector code."""
    gates=[('ry',2*t,j) for j in range(width)]
    for l in range(depth):
        for edge in (0,1):
            for j in range(edge,width-1,2):
                v=.62+.17*cos(.71*j+.37*l)
                gates.extend([('cx',j,j+1),('rz',2*v,j+1),('cx',j,j+1)])
        for j in range(width):
            a=.72+.25*sin(1.11*j+.53*l)
            b=.49+.18*cos(.87*j-.4*l)
            gates.extend([('rx',b+.23*sin(.87*l+.6*j),j),('ry',2*a*(t-pi/4),j),('rz',.37*cos(j+2*l),j)])
    return gates
def mov(g,offset):
    return (g[0],g[1],g[2]+offset) if g[0] in ('rx','ry','rz') else (g[0],*(i+offset for i in g[1:]))
def ops(k,l,n,width=K,depth=D):
    if not(0<=k<=M and 0<=l<=M and n>=1):raise ValueError('invalid pilot counts or visit count')
    a,b=theta(k/M),theta(l/M);c=2*width;out=c+1
    yield from feature(a,width,depth)
    yield from (mov(g,width) for g in feature(b,width,depth))
    yield ('h',c)
    for i in range(width):
        yield ('cx',width+i,i)
        yield ('ccx',c,i,width+i)
        yield ('cx',width+i,i)
    yield ('h',c)
    # Z rotation conditioned on the X-basis swap result, followed by X readout.
    # Initial and final Hadamards yield sin^2(angle/2) for Pr(1).
    yield ('h',out)
    delta=gains(n)*(b-a)
    yield ('rz',2*a+delta/2,out)
    yield ('cx',c,out)
    yield ('rz',delta/2,out)
    yield ('cx',c,out)
    yield ('h',out)
def export(k,l,n,width=K,depth=D):
    N=2*width+2
    txt=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{N}];','creg c[1];']
    for name,*s in ops(k,l,n,width,depth):
        if name.startswith('r'):name+=f'({s.pop(0):.17e})'
        txt.append(name+' '+','.join(f'q[{v}]' for v in s)+';')
    return '\n'.join(txt+[f'measure q[{N-1}] -> c[0];'])+'\n'

@lru_cache(maxsize=128)
def ij(n,j):
    ids=np.arange(n);a=ids[(ids&(1<<j))==0];return a,a+(1<<j)
def evolve(width,gates):
    v=np.zeros(1<<width,complex);v[0]=1.
    for name,*q in gates:
        if name=='cx':
            a,b=ij(len(v),q[-1]);m=(a&(1<<q[0]))!=0
            v[a[m]],v[b[m]]=v[b[m]],v[a[m]]
        else:
            t,j=q;a,b=ij(len(v),j);c=cos(.5*t);s=sin(.5*t)
            if name=='rx':v[a],v[b]=c*v[a]-1j*s*v[b],c*v[b]-1j*s*v[a]
            elif name=='ry':v[a],v[b]=c*v[a]-s*v[b],c*v[b]+s*v[a]
            elif name=='rz':v[a]*=c-1j*s;v[b]*=c+1j*s
            else:raise ValueError(name)
    return v

T=theta(np.arange(M+1)/M)
DELTA=(T[None,:]-T[:,None])*.5
BIN=np.array([comb(M,j) for j in range(M+1)])
IDX=np.arange(M+1)
@lru_cache(maxsize=32)
def kernel(width=K,depth=D):
    states=np.stack([evolve(width,feature(t,width,depth)) for t in T])
    return np.clip(abs(states.conj()@states.T)**2,0,1)
@lru_cache(maxsize=32)
def credit(kind):
    kind=kind.removesuffix('_shots')
    if kind=='dephase':return np.full((M+1,M+1),.5)
    if kind=='always':return np.ones((M+1,M+1))
    if kind=='product':return .5+.5*np.cos(2*DELTA)**(2*K)
    if kind=='weak':return .5+.5*kernel(K,1)
    if kind=='strong':return .5+.5*kernel(K,8)
    if kind=='plain':return np.zeros((M+1,M+1))
    return .5+.5*kernel()
def binmass(p):
    p=np.asarray(p)[...,None]
    return BIN*p**IDX*(1-p)**(M-IDX)
def single(k,l,n,kind='ideal'):
    k,l=np.asarray(k),np.asarray(l)
    t=T[k]+gains(n)*DELTA[k,l]
    return k/M+credit(kind)[k,l]*(np.sin(t)**2-k/M)

def response(p,r,n,kind='ideal'):
    p,r,n=np.broadcast_arrays(p,r,n);shape=p.shape
    p,r,n=p.ravel(),r.ravel(),n.ravel()
    # Quantized pilot tables plus exact, continuous node-dependent gain.
    ans=np.empty(len(n))
    for s in range(0,len(n),512):
        z=slice(s,s+512);A=binmass(p[z]);B=binmass(r[z])
        t=T[None,:,None]+gains(n[z])[:,None,None]*DELTA
        h=credit(kind)*(np.sin(t)**2-IDX[None,:,None]/M)
        ans[z]=p[z]+np.einsum('ik,ikl,il->i',A,h,B)
    return np.clip(ans.reshape(shape),0,1)
