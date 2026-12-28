"""Canonical MPS simulator for a real gate acting on the moving memory and one bit.

The initial physical site list is [E, S0, S1, ...]. At a visit the memory and
the target are adjacent. The logical basis of G is 2*signal + memory.
All retained states are normalized. No history or measurement is selected.
"""
from math import sqrt
import numpy as np

def evolve(seq, m, cap=None):
    """Return mixed-canonical tensors and diagnostics; no 2**m vector is used here.

    The final visit must be to bit 0. A cap of None retains all singular values
    above the standard double-precision numerical-rank tolerance.
    """
    if m<1 or not len(seq) or seq[0][0]!=0 or seq[-1][0]!=0:
        raise ValueError('Expected a nonempty path beginning and ending on bit zero.')
    if cap is not None and (not isinstance(cap,(int,np.integer)) or cap<1):
        raise ValueError('Bond cap must be a positive integer or None.')
    plus=np.full((1,2,1),1/sqrt(2.))
    sites=[np.array([1.,0.]).reshape(1,2,1)]+[plus]*m
    center=0
    worst=total=bound=0.
    peak=1;cuts=0;max_pre_error=0.
    eps=np.finfo(float).eps
    for k,(j,G) in enumerate(seq):
        if j<0 or j>=m or center not in (j,j+1):
            raise ValueError('The memory must be next to the active signal site.')
        # Move right when the next target is j+1, left if j-1. Finish at site 0.
        nxt=seq[k+1][0] if k+1<len(seq) else -1
        if abs(nxt-j)>1:
            raise ValueError('This simulator requires nearest-neighbor visits.')
        out=j+1 if nxt>j else j
        if nxt==j:out=center
        u,v=sites[j],sites[j+1]
        l,r=u.shape[0],v.shape[-1]
        xy=u.reshape(2*l,-1)@v.reshape(-1,2*r)
        # Rows order the physical output sites, columns order the input sites.
        # This absorbs the adjacent routing SWAP into the same exact gate.
        W=G.reshape(2,2,2,2)
        if center==j:W=W.swapaxes(2,3)
        if out==j:W=W.swapaxes(0,1)
        xy=(W.reshape(4,4)@xy.reshape(l,4,r)).reshape(2*l,2*r)
        U,s,Vt=np.linalg.svd(xy,full_matrices=False)
        nonzero=max(1,int(np.count_nonzero(s>eps*max(2*l,2*r)*s[0])))
        n=nonzero if cap is None else min(nonzero,cap)
        mass=float(s@s)
        max_pre_error=max(max_pre_error,abs(1.-mass))
        if abs(1.-mass)>2.e-8 or not np.isfinite(mass):
            raise ArithmeticError('State ceased to be normalized before truncation.')
        tail=s[n:]
        lost=float(tail@tail)/mass
        total+=lost;worst=max(worst,lost);bound+=sqrt(lost)
        peak=max(peak,n);cuts+=int(n<nonzero)
        sv=s[:n]/sqrt(float(s[:n]@s[:n]))
        if out==j:
            sites[j]=(U[:,:n]*sv).reshape(l,2,n)
            sites[j+1]=Vt[:n].reshape(n,2,r)
        else:
            sites[j]=U[:,:n].reshape(l,2,n)
            sites[j+1]=(sv[:,None]*Vt[:n]).reshape(n,2,r)
        center=out
    assert center==0
    info=dict(peak_bond=int(peak),final_bond=int(max(A.shape[-1] for A in sites)),
              discarded_sum=total,discarded_max=worst,truncations=cuts,
              gates=len(seq),norm_error=max_pre_error,error_bound=min(1.,bound))
    return sites,info

def amplitudes(sites):
    """Expand only when the complete output table is requested."""
    table=np.ones((1,1))
    for A in reversed(sites):
        l,_,r=A.shape
        table=(table@A.transpose(1,0,2).reshape(2*l,r).T).reshape(-1,l)
    return table.reshape(-1,2)

def simulate(seq,m,cap=None):
    """Return all M signal cell probabilities and diagnostics for one bond cap."""
    sites,info=evolve(seq,m,cap)
    psi=amplitudes(sites)
    q=np.einsum('ij,ij->i',psi,psi)
    norm=float(q.sum())
    info['norm_error']=max(info['norm_error'],abs(norm-1.))
    if not np.isfinite(norm) or abs(norm-1.)>2.e-8:
        raise ArithmeticError('Expanded output table is not normalized.')
    return q/norm,info

def sample(sites,rng,forced=None):
    """Sample m bits and evaluate their joint probability, without expanding the table.

    The final MPS is right-canonical beyond site 0. Keep the left memory as two
    rows and sum its two outcomes in every branch probability. forced, if given,
    requests the probability of a specified signal word instead of a random draw.
    """
    state=sites[0].reshape(2,-1)
    x=0;pr=1.
    for j,A in enumerate(sites[1:]):
        w=state@A.reshape(A.shape[0],-1)
        w=w.reshape(2,2,-1)
        p=np.einsum('ixj,ixj->x',w,w)
        if abs(float(p.sum())-1.)>1.e-8:
            raise ArithmeticError('Noncanonical suffix, invalid conditional probabilities.')
        p/=p.sum()
        bit=(int(rng.random()>=p[0]) if forced is None else (forced>>j)&1)
        if p[bit]<=0:return forced,0.
        x+=bit<<j;pr*=float(p[bit]);state=w[:,bit,:]/sqrt(p[bit])
    return x,pr
