"""Normalized Walsh transform for binding a cached loading template."""
import numpy as np
from functools import lru_cache
from scipy.linalg import hadamard
@lru_cache(None)
def had(n):return hadamard(n,dtype=float)/np.sqrt(n)
def W(x):
    D=x.shape[-1];b=1<<((D.bit_length()-1)//2)
    return (had(D//b)@x.reshape(-1,D//b,b)@had(b)).reshape(x.shape)
