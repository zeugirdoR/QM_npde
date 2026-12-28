"""Fixed bipartite history graph. No observations, labels or angles enter."""
from functools import lru_cache
import numpy as np
def rank2(rows):
    piv={}
    for x in rows:
        x=int(x)
        while x:
            p=x.bit_length()-1
            if p not in piv:piv[p]=x;break
            x^=piv[p]
    return len(piv)
@lru_cache(None)
def edges(m):
    n=m//2;h=m-n
    if not n:return ()
    rng=np.random.default_rng(593181+m)
    for _ in range(65536):
        C=rng.integers(0,2,(n,h),dtype=np.int8)
        if min(C.sum(1).min(),C.sum(0).min())<(2 if n>=3 else 1):continue
        if rank2([sum(int(C[i,j])<<j for j in range(h)) for i in range(n)])==n:
            return tuple((i,n+j) for i in range(n) for j in range(h) if C[i,j])
    raise ArithmeticError('no full row rank history graph found')
@lru_cache(None)
def phase(m):
    k=np.arange(1<<m);p=np.zeros_like(k)
    for i,j in edges(m):p^=(k>>i)&(k>>j)&1
    return 1.-2.*p
