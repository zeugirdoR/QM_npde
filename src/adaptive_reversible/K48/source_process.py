"""Synthetic input instrument, separate from every classical estimator."""
import numpy as np
from freezer import bind
import adaptive_magnifier as a
def records():
    rng=np.random.default_rng(2027010248)
    y=np.empty((48,30000),np.uint8)
    for mat,s in zip(y,bind(),strict=True):
        p=a.exact_statevector(s.edge,s.alpha,s.theta)**2
        c=np.cumsum(p);c[-1]=1.
        mat[:]=np.searchsorted(c,rng.random(30000),side='right')
    return y.tobytes()
