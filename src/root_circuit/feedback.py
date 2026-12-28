"""Measurement-driven fit. No state vectors in the learner, only in local test backends."""
import numpy as np
from math import atan2,sqrt,log,cos,sin
from roots import target,pair_indices,fwht,mask_insert,validation_loss,emit,simulate,measured_density

def advance(grid,counts,batch,shots,limit,valid=None,checkpoints=None):
    """Query prefix circuits, once per new angle. No truth, gradients or amplitudes from backend."""
    g=grid
    a=target(counts)
    gates=[]
    psi=np.full(g.M,1/sqrt(g.M)) # known uniform initial state
    best=(validation_loss(psi**2,valid),0) if valid is not None else None
    # R_j bounds both component ratios for any pair differing only at j.
    # The initial plus state has all ratios one. Only O(m) safety state is used.
    R=np.ones(g.m)
    frozen=0
    history=[]
    for step in range(limit):
        t=step%g.m
        i,j=pair_indices(g.m,t)
        slopes=fwht(a[j]*psi[i]-a[i]*psi[j])
        z=int(np.argmax(np.abs(slopes)))
        b=float(slopes[z])
        theta=atan2(b,float(a@psi))
        # Cap u=|tan theta| to ensure every component stays strictly positive.
        mask=mask_insert(z,t)
        cap=np.arctan(.80/R[t])
        theta=float(np.clip(theta,-cap,cap))
        u=abs(np.tan(theta));v=u*R[t]
        gates.append((t,mask,theta))
        # Use the old ratio bounds on the right of the recursion.
        different=((mask>>np.arange(g.m)) & 1).astype(bool)
        new=np.where(different,R*(1+v)/(1-v),
                     np.minimum(R*(1-u/R[t])/(1-v),(R-v/R)/(1-v)))
        new[t]=(R[t]+u)/(1-v)
        R=np.maximum(1.,new)
        assert v<1
        frozen=frozen+1 if abs(theta)<1e-6 else 0
        # Validation needs the latest prefix. Refit does not need an extra query at the end.
        if valid is not None or step+1<limit:
            freq=batch(g,gates,shots)
            if freq.shape!=(g.M,) or np.any(freq<0) or not np.isclose(freq.sum(),1,atol=1e-12,rtol=0):
                raise ValueError('Invalid full batch')
            psi=np.sqrt(freq)
            if valid is not None:
                score=validation_loss(freq,valid)
                history.append(score)
                if score<best[0]:best=(score,len(gates))
        if frozen>=g.m:break
    if checkpoints is not None:checkpoints.extend(history)
    return gates if valid is None else best[1]

def learn(g,X,batch,shots,rounds=4):
    tr,val,full=g.split(X)
    pick=advance(g,tr,batch,shots,rounds*g.m,val)
    return advance(g,full,batch,shots,pick)

class SimulatedBatches:
    """Incremental ideal prefix simulator. Each requested shot is still charged.
    The validation fit and refit have separate prefixes. This simulator avoids
    recomputing a common prefix. The learner receives frequencies only.
    """
    def __init__(self,rng):
        self.rng=rng
        self.calls=self.shots=self.cx_shots=0
        self.last=None
    def __call__(self,g,gates,shots):
        from roots import parity_lut
        if self.last is None or self.last!=gates[:-1]:
            self.state=np.full(g.M,1/sqrt(g.M))
            self.sign=parity_lut(g.m)
            new=gates
        else:new=gates[-1:]
        for t,mask,theta in new:
            i,j=pair_indices(g.m,t)
            x,y=self.state[i],self.state[j]
            sign=self.sign[i&mask]
            self.state[i]=cos(theta)*x-sin(theta)*sign*y
            self.state[j]=cos(theta)*y+sin(theta)*sign*x
        assert self.state.min()>0
        self.last=gates.copy()
        self.calls+=1;self.shots+=shots
        self.cx_shots+=shots*sum(2*mask.bit_count() for _,mask,_ in gates)
        prob=self.state**2
        k=self.rng.multinomial(shots,prob/prob.sum())
        assert k.sum()==shots
        return k/shots

def run_backend(grid,X,backend,training_shots=65536,readout_shots=65536):
    """Offline interface. backend(qasm_text, shots) must return all integer word counts.
    The program changes after feedback. There are no implicit retries or filtering.
    """
    schedule=[]
    def batch(g,gates,shots):
        program=emit(g.m,gates)
        counts=backend(program,shots)
        p=measured_density(counts,g,shots)
        schedule.append((len(gates),shots,program.count('cx ')))
        return p
    gates=learn(grid,X,batch,training_shots)
    p=batch(grid,gates,readout_shots)
    return gates,p,schedule
