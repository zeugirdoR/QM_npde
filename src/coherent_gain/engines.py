"""Benchmark-only simulators and exact classical controls, separate from the learner."""
from math import pi,sqrt
import numpy as np
from gain import distribution,decode

def state(m,pulses):
    # Fast array propagation for ordered gates. Simulation uses a classical array.
    x=np.ones(1)
    parity=np.ones(1<<m)
    for j in range(m):
        parity[1<<j:2<<j]=-parity[:1<<j]
        a=np.full(len(x),pi/4)
        label=np.arange(len(x))
        for t,s,u in pulses:
            if j==t:a+=u*parity[label&s]
        x=np.concatenate((x*np.cos(a),x*np.sin(a)))
    return x

def mean(d,pulses):
    factors=np.cos(d.angles/2)
    idx=np.searchsorted(d.symbols,d.counts)
    return float(factors[idx]@state(d.m,pulses)/sqrt(d.M))

class Engine:
    def __init__(self,mode,rng,budget):
        self.mode=mode;self.rng=rng;self.budget=budget;self.tape=[]
        self.static={};self.calls=0;self.uses=0;self.pulses=0
        self.ccx=0;self.logical_cx=0;self.width=0
    def prepare(self,d):
        # Cost of the explicit integer-count ROM and count-controlled flag
        # in qasm.py. Every A or A-inverse includes both load and uncompute.
        if self.mode=='exact':
            self.static[id(d)]=(np.cos(d.angles/2)[np.searchsorted(d.symbols,d.counts)]/sqrt(d.M),0,0,0)
            return
        nz=int(np.count_nonzero(d.counts))
        cnt=sum(int(n).bit_count() for n in d.counts)
        qrom_ccx=4*(d.m-1)*nz
        flag_ccx=2*d.k*len(d.symbols)
        scratch=max(d.m-1,d.k)
        self.static[id(d)]=(np.cos(d.angles/2)[np.searchsorted(d.symbols,d.counts)]/sqrt(d.M),
                            qrom_ccx+flag_ccx,2*cnt+2*len(d.symbols),d.m+d.k+2+scratch)
    def __call__(self,d,pulses):
        w,ccx,cx,width=self.static[id(d)]
        mu=float(w@state(d.m,pulses))
        if self.mode=='phase':
            L=self.budget
            p=distribution(mu,L)
            y=self.rng.choice(L,p=p/p.sum())
            z=float(decode(y,L));calls=2*L-1
        elif self.mode=='sign':
            calls=self.budget
            k=self.rng.binomial(calls,np.clip((1+mu)/2,0,1))
            z=2*k/calls-1
        elif self.mode=='exact':z=mu;calls=0
        else:raise ValueError(self.mode)
        self.calls+=1
        self.uses+=calls
        self.pulses+=calls*len(pulses)
        self.ccx+=ccx*calls
        self.logical_cx+=calls*(cx+sum(2*s.bit_count()+2 for _,s,t in pulses))
        self.width=max(self.width,width)
        self.tape.append((mu,z))
        return z

class Replay:
    """Controller-only timing. No simulated or actual device cost."""
    def __init__(self,tape):self.it=iter(tape)
    def __call__(self,d,pulses):return next(self.it)[1]
