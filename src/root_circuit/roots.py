"""Noncommuting positive-amplitude density model with a classical Hellinger fit.

The logical convention is little-endian. Qubit t stores bit t of the cell label.
A pulse exp(-i theta Y_t product_{j in S} Z_j) acts as an angle +theta or
-theta rotation on every pair that differs only in bit t.  Controls S are a
bit mask. All rotations are trained from rows, without a density oracle.
"""
from dataclasses import dataclass
import numpy as np
from math import sqrt, cos, sin, atan2, pi
from scipy.special import gammaln

@dataclass(frozen=True)
class Grid:
    d:int
    bits:int
    @property
    def m(self):return self.d*self.bits
    @property
    def B(self):return 1<<self.bits
    @property
    def M(self):return 1<<self.m
    def labels(self,X):
        if X.ndim!=2 or X.shape[1]!=self.d or not np.all((0<=X)&(X<1)):
            raise ValueError('Use finite rows in [0,1)^d')
        return (self.B*X).astype(np.int64) @ (1<<(self.bits*np.arange(self.d)))
    def counts(self,X):return np.bincount(self.labels(X),minlength=self.M)
    def split(self,X):
        ids=self.labels(X)
        k=3*len(ids)//4
        a=np.bincount(ids[:k],minlength=self.M)
        b=np.bincount(ids[k:],minlength=self.M)
        return a,b,a+b

def fwht(x):
    """Unnormalized Walsh transform on a vector of length a power of two."""
    w=x.copy()
    step=1
    while step<len(x):
        u=w.reshape(-1,2*step)
        v=u[:,:step].copy()
        u[:,:step]+=u[:,step:]
        u[:,step:]=v-u[:,step:]
        step*=2
    return w

def target(counts,alpha=.5):
    # Posterior mean of sqrt(cell mass), normalized to unit Euclidean norm.
    a=counts+alpha
    t=np.exp(gammaln(a+.5)-gammaln(a))
    return t/np.linalg.norm(t)

def validation_loss(p,v):
    # A tiny uniform floor is used only to compare models on the validation rows.
    return -np.log(.999*p+.001/p.size)@v/v.sum()

def pair_indices(m,t):
    z=np.arange(1<<(m-1))
    i=(z&((1<<t)-1)) | ((z>>t)<<(t+1))
    return i,i+(1<<t)

def mask_insert(mask,t):
    return int((mask&((1<<t)-1))|((mask>>t)<<(t+1)))

def parity_lut(m):
    # plus/minus signs for the parity of every word
    p=np.ones(1<<m)
    for i in range(m):p[1<<i:2<<i]=-p[:1<<i]
    return p

def descend(counts,steps,save=(),single=False,check=False):
    """Greedy repeated sweeps. Each gate maximizes alignment on its safe arc."""
    m=len(counts).bit_length()-1
    assert len(counts)==1<<m
    a=target(counts)
    psi=np.full(len(a),1/sqrt(len(a)))
    ix=[pair_indices(m,t) for t in range(m)]
    parity=parity_lut(m)
    gates=[]
    saved={}
    if 0 in save:saved[0]=psi.copy()
    overlap=float(psi@a)
    # Most significant and least significant positions get a turn every sweep.
    for step in range(steps):
        t=step%m
        i,j=ix[t]
        x,y=psi[i],psi[j]
        difference=a[j]*x-a[i]*y
        # All possible parity controls are ranked by the magnitude of the derivative.
        if single:
            mask=0
            grad=float(difference.sum())
        else:
            grad_all=fwht(difference)
            sel=int(np.argmax(abs(grad_all)))
            grad=float(grad_all[sel])
            mask=mask_insert(sel,t)
        # K psi, K=-i Y_t Z_S. Positive amplitudes are maintained with margin.
        chi=parity[i&mask]
        direction=1. if grad>=0 else -1.
        # In the ascent direction only one of each pair can decrease.
        pos=direction*chi>0
        z=np.where(pos,x/y,y/x)
        theta=direction*min(atan2(abs(grad),overlap),0.85*np.arctan(z.min()))
        c,s=cos(theta),sin(theta)
        psi[i]=c*x-s*chi*y
        psi[j]=c*y+s*chi*x
        if abs(theta)>1e-15:gates.append((t,mask,float(theta)))
        value=float(psi@a)
        if check:
            assert value>=overlap-5e-13 and psi.min()>0
            assert abs(psi@psi-1)<5e-13
            assert abs(value-c*overlap-s*grad)<5e-13
        overlap=value
        if step+1 in save:saved[step+1]=psi.copy()
    return psi,gates,saved

def fit(grid,X,check=False,single=False):
    """Tune the number of sweeps on a 75/25 split. Refit from all rows."""
    tr,val,full=grid.split(X)
    sweeps=[0,1] if single else [0,1,2,4,8,16]
    checkpoints=[grid.m*s for s in sweeps]
    _,_,states=descend(tr,max(checkpoints),checkpoints,single=single,check=check)
    loss=[validation_loss(states[i]**2,val) for i in checkpoints]
    it=checkpoints[int(np.argmin(loss))]
    state,gates,_=descend(full,it,single=single,check=check)
    return state,gates,it//grid.m

def commute(a,b):
    i,A,_=a
    j,B,_=b
    return ((A>>j)&1)==((B>>i)&1)

def emit(m,gates):
    """Native CX sandwiches flip the target Y sign for odd control parity."""
    lines=['OPENQASM 2.0;','include "qelib1.inc";',f'qreg q[{m}];',f'creg c[{m}];']
    lines += [f'h q[{j}];' for j in range(m)]
    for t,mask,theta in gates:
        assert not (mask&(1<<t))
        cx=[f'cx q[{j}],q[{t}];' for j in range(m) if mask&(1<<j)]
        lines.extend(cx)
        # Fixed decimal form is accepted by OpenQASM 2 parsers.
        lines.append(f'ry({2*theta:.19f}) q[{t}];')
        lines.extend(cx[::-1])
    lines += [f'measure q[{j}] -> c[{j}];' for j in range(m)]
    return '\n'.join(lines)+'\n'

def simulate(text):
    """Independent real state-vector interpreter for the emitted H, CX, Ry subset."""
    import re
    lines=text.splitlines()
    m=int(re.search(r'\[(\d+)\]',lines[2])[1])
    idx=np.arange(1<<m)
    psi=np.zeros(len(idx));psi[0]=1.
    seen=[]
    for line in lines[4:]:
        if line.startswith('measure '):
            j,k=map(int,re.findall(r'\[(\d+)\]',line))
            assert j==k
            seen.append(j)
            continue
        wires=list(map(int,re.findall(r'q\[(\d+)\]',line)))
        j=wires[0]
        bit=(idx>>j)&1
        if line.startswith('cx '):
            psi=psi[idx^(bit<<wires[1])]
        elif line.startswith('h '):
            psi=((1-2*bit)*psi+psi[idx^(1<<j)])/sqrt(2.)
        elif line.startswith('ry('):
            half=.5*float(line.split('(')[1].split(')')[0])
            psi=cos(half)*psi+sin(half)*(2*bit-1)*psi[idx^(1<<j)]
        else:raise ValueError(line)
    assert seen==list(range(m))
    return psi

def incoherent(m,gates):
    """Logical-basis dephasing after the initial plus state and every pulse."""
    p=np.ones(1<<m)/(1<<m)
    i=np.arange(1<<m)
    for t,mask,theta in gates:
        p=cos(theta)**2*p+sin(theta)**2*p[i^(1<<t)]
    return p

def measured_density(counts,grid,shots):
    """All shots enter. A missing or malformed record fails the batch."""
    out=np.zeros(grid.M,dtype=np.int64)
    for word,count in counts.items():
        if len(word)!=grid.m or set(word)-set('01') or not isinstance(count,(int,np.integer)) or count<0:
            raise ValueError('Expected full binary words and nonnegative integer counts')
        out[int(word,2)]+=count
    if shots<=0 or out.sum()!=shots:raise ValueError('Incomplete acquisition')
    return out/shots
