"""Gray-code indices and logical wire depth."""
from collections import Counter
from functools import lru_cache
import numpy as np
@lru_cache(None)
def gray(n):
    a=np.arange(n);return a^(a>>1)
def wiredepth(ops):
    clocks=Counter()
    for gate,*params in ops:
        if gate in ('ry','cu1','u1'):params=params[1:]
        k=max(clocks[j] for j in params)+1
        for j in params:clocks[j]=k
    return max(clocks.values())
