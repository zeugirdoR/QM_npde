"""Train every local pulse of a persistent two-leg Droplet ladder.

The trainer uses exact classical state vectors, including all environment amplitudes.
Run with Python 3 and NumPy. No external services are used.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from math import pi,sqrt
from time import perf_counter
import numpy as np

BETA=.49
ALPHA=.01
ROUNDS=3
STEPS=8

def data(m,law):
    M=1<<m
    i=np.arange(M)
    if law=='ridge':
        # Exact cell probabilities of the density used in the earlier ladder test.
        b=1<<(m//2)
        x,y=(i%b+.5)/b,(i//b+.5)/b
        f=(1+.82*np.sinc(1/b)**2*np.cos(2*pi*(y-x))
           +.13*np.sinc(1/b)*np.sinc(2/b)*np.cos(2*pi*(x+2*y)))/M
    elif law=='product':
        # Positive control. Independent bits are directly expressible by Y rotations.
        z=1.-2*((i[:,None]>>np.arange(m))&1)
        f=(1+z*(.3*np.cos(.9*np.arange(m)+.2))).prod(1)/M
    else:raise KeyError(law)
    assert f.min()>0 and abs(f.sum()-1)<1.e-12
    rng=np.random.default_rng(4711+31*m+(1 if law=='ridge' else 2))
    # Multinomial folds give the same count law as iid rows partitioned into quarters.
    folds=rng.multinomial(1024,f,size=4)
    return f,folds

def targets(folds):
    N=folds.sum(0)
    n=N-folds
    p=(n+ALPHA)/(n.sum(1,keepdims=True)+ALPHA*n.shape[1])
    return np.sqrt(p).T

def score(F,r):
    # r = nonnegative, normalized root of the signal marginal
    z=np.maximum(0.,1.-2*BETA*(1.-F.T@r))
    cost=2*np.sum((z-1.)**2)+8*BETA*(z@(1.-F.T@r))
    return float(cost),z

def reference(F):
    # For c=1, beta=.49, all weights are positive. The secular solution
    # with L > 2 beta lambda_max(F.T@F) is the unrestricted global optimum.
    G=F.T@F
    vals,V=np.linalg.eigh(G)
    a=V.T@np.full(F.shape[1],1-2*BETA)
    lo=2*BETA*vals[-1];hi=lo+np.sqrt(vals[-1])*np.linalg.norm(a)+1
    for _ in range(56):
        L=(lo+hi)/2
        y=a/(L-2*BETA*vals)
        if vals@(y*y)>1:lo=L
        else:hi=L
    r=F@(V@(a/(hi-2*BETA*vals)))
    return r/np.linalg.norm(r)

def gates(m,rounds):
    # E occupies the m low bits and S the m high bits.
    seq=[]
    for _ in range(rounds):
        for p in ('Y','Z','ZZ'):
            for off in (m,0):
                for j in range(m-(p=='ZZ')):
                    seq.append((p,off+j))
        seq.extend(('XX',j) for j in range(m))
    return seq

class Ladder:
    def __init__(self,m,rounds):
        self.m=m;self.M=1<<m;self.seq=gates(m,rounds)
        ids=np.arange(self.M**2,dtype=np.int32)
        self.index={}
        self.phase={}
        for p,j in self.seq[:7*m-2]:
            if p=='Y':
                self.index[p,j]=ids^(1<<j)
                self.phase[p,j]=-1j*(1-2*((ids>>j)&1))
            elif p=='XX':self.index[p,j]=ids^(1<<j)^(1<<(j+m))
            elif p=='Z':self.phase[p,j]=1.-2*((ids>>j)&1)
            else:self.phase[p,j]=1.-2*(((ids>>j)^(ids>>(j+1)))&1)
        self.start=np.zeros(self.M**2,complex)
        self.start[::self.M]=1/sqrt(self.M)

    def P(self,v,g):
        if g in self.index:v=v[self.index[g]]
        return self.phase[g]*v if g in self.phase else v

    def gate(self,v,g,theta):
        return np.cos(theta)*v-1j*np.sin(theta)*self.P(v,g)

    def forward(self,angles,v=None,lo=0,hi=None):
        if v is None:v=self.start
        for g,t in zip(self.seq[lo:hi],angles[lo:hi]):v=self.gate(v,g,t)
        return v

    def root(self,v):
        return np.linalg.norm(v.reshape(self.M,self.M),axis=1)

    def train(self,F,steps=STEPS):
        # Nonzero seed independent of the observations. Each occurrence is free.
        rng=np.random.default_rng(29540+self.m)
        angles=rng.uniform(-.12,.12,len(self.seq))
        state=self.forward(angles)
        r=self.root(state)
        initial_cost,z=score(F,r)
        hist=[initial_cost]
        worst=0.
        for _ in range(steps):
            # Freeze a lower bound tangent to the sum of output row norms.
            unit=np.zeros((self.M,self.M),complex)
            unit[:,0]=1
            np.divide(state.reshape(unit.shape),r[:,None],out=unit,where=r[:,None]>0)
            C=(unit*(F@z)[:,None]).ravel()
            old_alignment=np.vdot(C,state).real
            B=state
            for j in reversed(range(len(self.seq))):
                g=self.seq[j]
                # Undo the old prefix's last gate. C runs back through updated suffix.
                B=self.gate(B,g,-angles[j])
                a=np.vdot(C,B).real;b=np.vdot(C,self.P(B,g)).imag
                if np.hypot(a,b)>1.e-14:
                    prev=a*np.cos(angles[j])+b*np.sin(angles[j])
                    angles[j]=np.arctan2(b,a)
                    new=a*np.cos(angles[j])+b*np.sin(angles[j])
                    worst=max(worst,prev-new)
                C=self.gate(C,g,-angles[j])
            assert np.max(abs(self.start-B))<1.e-11
            assert np.vdot(C,self.start).real>=old_alignment-1.e-11
            state=self.forward(angles)
            r=self.root(state)
            assert abs(r@r-1)<1.e-11
            action,z=score(F,r)
            assert action<=hist[-1]+1.e-10
            hist.append(action)
        assert worst<1.e-11
        return state,angles,np.asarray(hist)

def H(f,p):return np.linalg.norm(np.sqrt(f)-np.sqrt(p))/sqrt(2)

def dense_check():
    m=2;L=Ladder(m,ROUNDS)
    pauli={'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1.,-1.])}
    rng=np.random.default_rng(3190)
    ang=rng.uniform(-.5,.5,len(L.seq))
    a=rng.normal(size=16)+1j*rng.normal(size=16)
    a/=np.linalg.norm(a)
    v=a.copy()
    worst=0.
    for (p,k),theta in zip(L.seq,ang):
        mats=[np.eye(2) for _ in range(2*m)]
        mats[k]=pauli[p[0]]
        if len(p)>1:mats[k+(m if p=='XX' else 1)]=pauli[p[1]]
        P=np.eye(1)
        for mat in mats[::-1]:P=np.kron(P,mat)
        worst=max(worst,np.max(abs(P@v-L.P(v,(p,k)))))
        v=(np.cos(theta)*np.eye(len(v))-1j*np.sin(theta)*P)@v
    worst=max(worst,np.max(abs(v-L.forward(ang,a))))
    assert worst<1.e-12
    print('Dense Kronecker gate check, max error %.4g'%worst)

def dephase_effect(L,ang,state):
    # Freeze the learned gates. Dephase E after period 1, sum every branch.
    b=7*L.m-2
    first=L.forward(ang,hi=b).reshape(L.M,L.M)
    out=np.zeros(L.M)
    for j in range(L.M):
        a=np.zeros_like(first)
        a[:,j]=first[:,j]
        out+=L.root(L.forward(ang,a.ravel(),lo=b))**2
    assert abs(out.sum()-1)<1.e-11
    return np.abs(L.root(state)**2-out).sum()/2

def bit_product(folds,m):
    n=folds.sum(0)
    bits=((np.arange(len(n))[:,None]>>np.arange(m))&1)
    p=(n@bits+.5)/(n.sum()+1.)
    return np.where(bits,p,1.-p).prod(1)

def run(m,law):
    f,folds=data(m,law)
    start=perf_counter();F=targets(folds);u=reference(F)
    direct_ms=1.e3*(perf_counter()-start)
    start=perf_counter();prod=bit_product(folds,m)
    product_ms=1.e3*(perf_counter()-start)
    start=perf_counter();F=targets(folds);L=Ladder(m,ROUNDS)
    state,ang,hist=L.train(F)
    q=L.root(state)**2
    ms=1.e3*(perf_counter()-start)
    raw=folds.sum(0)+ALPHA;raw=raw/raw.sum()
    direct,_=score(F,u)
    assert direct<=hist[-1]+1.e-10
    shot=np.random.default_rng(708+m).multinomial(65536,q/q.sum())
    assert shot.sum()==65536
    ev=np.linalg.svd(state.reshape(L.M,L.M),compute_uv=False)**2
    ev=ev[ev>0]
    entropy=-ev@np.log2(ev)
    mask=np.array([g[0]=='XX' for g in L.seq])
    q_off=L.root(L.forward(ang*(~mask)))**2
    tv_xx=.5*np.abs(q-q_off).sum()
    print(f'{law} m={m} pulses={len(ang)} action',*(f'{x:.7f}' for x in hist))
    print('   direct_action %.7f  H_raw %.7f  H_direct %.7f  H_learned %.7f  H_shots %.7f'%(direct,H(f,raw),H(f,u*u),H(f,q),H(f,shot/65536)))
    print('   H_bit_product %.7f  ms_bit_product %.4f'%(H(f,prod),product_ms))
    print('   ms_direct %.4f  ms_learned %.3f  entropy_bits %.7f  TV_XX_off %.7f'%(direct_ms,ms,entropy,tv_xx))
    if m==4:
        print('   TV_dephase_after_one %.9f'%dephase_effect(L,ang,state))
        print('   first_period_XX_angles',*(f'{v:.7f}' for v in ang[mask][:m]))
    print(flush=True)

if __name__=='__main__':
    dense_check()
    for law in ('ridge','product'):
        for m in (4,6,8):run(m,law)
