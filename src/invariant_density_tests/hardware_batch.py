"""Offline interface for a per-row quantum processor. No job submission.

The backend callback must accept OpenQASM 2 text and a shot count, then
return a dict mapping classical bit strings (most significant first) to
counts. It must include all shots. No implicit retries or filtering.
The example demonstrates the interface with an exact local emulator only.
"""
from collections import Counter
from numbers import Integral
import numpy as np
import circuit_check as c

def plan(x,scale,shots,seed):
    """Group identical inputs without modifying their scheduled multiplicities."""
    if int(shots)!=shots or shots<1:
        raise ValueError('Use a positive shot budget.')
    rng=np.random.default_rng(seed)
    labels=c.encode(x)
    scheduled=np.bincount(rng.choice(labels,size=shots,replace=True),minlength=c.M)
    for idx in np.flatnonzero(scheduled):
        yield int(idx), c.emit(idx,scale), int(scheduled[idx])

def read_counts(counts,shots):
    result=np.zeros(c.M,dtype=np.int64)
    for digits,number in counts.items():
        if len(digits)!=c.m or set(digits)-set('01'):
            raise ValueError('Use a single full classical output word in descending bit order.')
        if not isinstance(number,Integral) or number<0:
            raise ValueError('Expected raw integer counts.')
        result[int(digits,2)]+=int(number)
    if result.sum()!=shots:
        raise RuntimeError('Incomplete shot record. Report this run as failed.')
    return result

def fit_from_backend(x,scale,shots,seed,backend):
    """Return all estimated bin masses. Multiply by c.M for density values."""
    total=np.zeros(c.M,dtype=np.int64)
    for _,program,count in plan(x,scale,shots,seed):
        total+=read_counts(backend(program,count),count)
    assert total.sum()==shots
    return total/shots

if __name__=='__main__':
    rng=np.random.default_rng(42)
    def demo(program,count):
        p=c.statevector(program)
        labels=rng.choice(c.M,size=count,p=p/p.sum())
        return Counter(format(z,'0%db'%c.m) for z in labels)
    x=rng.random((6,c.d))
    masses=fit_from_backend(x,.5,128,140,demo)
    assert masses.sum()==1
    assert read_counts({'0'*(c.m-1)+'1':5},5)[1]==5
    try:read_counts({'0'*c.m:4},5)
    except RuntimeError:pass
    else:raise RuntimeError('Missing shot was not detected.')
    print('Test backend passed 128 scheduled measurements. No physical device accessed.')
