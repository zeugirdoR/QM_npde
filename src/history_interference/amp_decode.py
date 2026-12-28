"""Unconditional cell-mass decoder for a real, orthogonal pair-amplitude basis."""
from math import isqrt
from operator import index
import numpy as np


def width(k):
    """Number of sites from 1 + N + N(N-1)/2 rows."""
    n=(isqrt(8*(k-1)+1)-1)//2 if k>=2 else 0
    if n<1 or 1+n*(n+1)//2!=k:
        raise ValueError("Expected one reference, N singles, and all pairs")
    return n


def from_counts(R,counts,*,batch=128):
    """Average the squared roots for all recorded outcomes.

    R contains real weighted basis rows, ordered as the empty set, singles
    0 through N-1, then i<j pairs in lexicographic order. Use a counts
    mapping or a one-pass iterable of (integer or binary key, weight).
    The rightmost bit is site 0. Every weight must be finite and nonnegative.
    Returns normalized cell masses, not density heights.
    """
    R=np.asarray(R)
    if R.ndim!=2 or not R.shape[1] or not np.isrealobj(R):
        raise ValueError("Expected a nonempty real matrix")
    R=np.asarray(R,dtype=float)
    if not np.isfinite(R).all():
        raise ValueError("Nonfinite basis entry")
    k,D=R.shape
    n=width(k)
    batch=index(batch)
    if batch<1:
        raise ValueError("Batch length must be positive")
    i,j=np.triu_indices(n,1)
    rows=np.ones((batch,k))
    weights=np.empty(batch)
    # For small k, accumulating a Gram matrix amortizes the final map
    # over many shots. For wide fits avoid a large k by k allocation.
    gram=np.zeros((k,k)) if k<=256 and k<=D else None
    q=np.zeros(D)

    def add(m):
        v=rows[:m]
        v[:,1+n:]=v[:,1+i]*v[:,1+j]
        if gram is not None:
            gram[:]+=v.T@(weights[:m,None]*v)
        else:
            q[:]+=weights[:m]@np.square(v@R)

    stream=counts.items() if hasattr(counts,'items') else iter(counts)
    pos=0
    total=0.
    for key,num in stream:
        if isinstance(key,str):
            s=''.join(key.split())
            if not s or set(s)-{'0','1'}:
                raise ValueError("Expected a binary string")
            y=int(s,2)
        else:
            y=index(key)
        w=float(num)
        if not 0<=y<1<<n or w<0 or not np.isfinite(w):
            raise ValueError("Outcome outside the register or invalid weight")
        rows[pos,1:1+n]=[1.-2.*((y>>t)&1) for t in range(n)]
        weights[pos]=w
        total+=w
        pos+=1
        if pos==batch:
            add(pos)
            pos=0
    if pos:
        add(pos)
    if not total>0 or not np.isfinite(total):
        raise ValueError("Expected positive finite total weight")
    if gram is not None:
        q=np.einsum('ij,ij->j',R,gram@R)
    q/=total
    if not np.isfinite(q).all() or q.min()<-1.e-10 or abs(q.sum()-1.)>1.e-9:
        raise ValueError("Invalid masses. Check the orthogonal weighted basis")
    q=np.maximum(q,0.)
    return q/q.sum()
