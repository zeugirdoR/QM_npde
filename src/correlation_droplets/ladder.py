"""Explicit Hellinger-optimal nested planes. The compact compiler fuses their state preparation."""
import numpy as np
import chip,cor_gate,base

def order(d,bits):
    return [j*bits+t for t in reversed(range(bits)) for j in range(d)]

def stages(c,priority):
    D=c.size;m=D.bit_length()-1
    assert sorted(priority)==list(range(m)) and c[0]>0
    ids=np.zeros(1,dtype=int)
    for j,wire in enumerate(priority):
        ids=np.r_[ids,ids^(1<<wire)]
        left,right=c[ids].reshape(2,-1);u=np.linalg.norm(left);v=np.linalg.norm(right)
        if not v:yield ids,[];continue
        if j==0:
            yield ids,[('ry',2*np.arctan2(right[0],left[0]),wire)]
            continue
        # A block diagonal unitary on the lower address bits, controlled by the new bit.
        # Signed _load starts with a single flag Ry. Removing it keeps both conditional unitaries.
        cond=cor_gate._load(priority[:j+1],np.r_[left/u,right/v]/np.sqrt(2))[1:]
        angles=np.zeros(1<<j);angles[0]=2*np.arctan2(v,u)
        yield ids,base.inverse(cond)+chip.mux('ry',wire,priority[:j],angles)+cond

def fan(m):
    return [('cx',j,j+t) for j in range(m) for t in (m,2*m)]

def ops(P,tau,priority):
    m=P.m;E=fan(m);gates=[]
    for ids,group in stages(P.c,priority):
        if group:gates+=E[::-1]+group+E
    # Restore the zero counters just for the initialization of r.
    remaining=cor_gate.ops(P.c,P.l,P.p,P.specs(tau),True)
    skip=len(cor_gate._load(list(range(m)),P.c))
    return gates+E[::-1]+remaining[skip:]

def qasm(P,tau,priority):
    return chip.export(ops(P,tau,priority),3*P.m)
